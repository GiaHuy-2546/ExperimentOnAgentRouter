import sys, os, json, time, argparse, asyncio, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm
from graph_build import load_agents, process_dataset, load_data_samples
from graph_build.embedders import HFBertEmbedder
from graph_build.process import process_dataset_parallel
from graph_build.utils import normalize_space, md5, extract_entities_and_semantic_edges_from_doc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        type=str,
        choices=["newsqa", "hotpotqa", "2wiki", "triviaqa", "vimqa", "viquad"],
        default="hotpotqa",
    )
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--limit", type=int, default=-1)

    ap.add_argument("--out_json", type=str, default="data/graphs_json")
    ap.add_argument("--out_pyg", type=str, default="data/graphs_pyg.pt")

    ap.add_argument("--embed_backend", type=str, choices=["bert", "sbert", "hash"], default="bert")
    ap.add_argument("--embed_model", type=str, default="bert-base-uncased")
    ap.add_argument("--embed_pooling", type=str, choices=["mean", "cls", "first_last_avg"], default="mean")
    ap.add_argument("--embed_max_length", type=int, default=256)
    ap.add_argument("--embed_batch_size", type=int, default=64)
    ap.add_argument("--embed", type=int, default=1)
    ap.add_argument("--embed_device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--embed_mode", type=str, choices=["id_only", "rich"], default="id_only")
    ap.add_argument("--include_struct_feat", type=int, default=0)

    ap.add_argument("--hash_dim", type=int, default=256)

    ap.add_argument("--agents_cfg", type=str, default="")
    ap.add_argument("--kg_mode", type=str, choices=["llm", "zero_llm"], default="llm",
                    help="'llm' = 24x LLM agent-entity linking; 'zero_llm' = H5 0-LLM semantic-structural linking")
    ap.add_argument("--fix_kg_llm", type=int, default=0,
                    help="1 = pass rel_triples & is_qhit to LLM choose() in llm mode (fixes BASELINE_NOTES #3)")
    ap.add_argument("--bidirectional_rel", type=int, default=0,
                    help="1 = add inc:src_rev and inc:tgt_rev reverse edges (H1)")
    ap.add_argument("--sem_qref", type=int, default=0,
                    help="1 = union lexical q_ref with semantic match_question_entities_sem (H1)")

    ap.add_argument("--use_llm", type=int, default=1)
    ap.add_argument("--llm_model", type=str, default="")
    ap.add_argument("--llm_temp", type=float, default=0.0)
    ap.add_argument("--llm_max_tokens", type=int, default=400)
    ap.add_argument("--overwrite", type=int, default=0, help="1=rebuild graphs even if JSON already exists")
    ap.add_argument("--extract_only", type=int, default=0, help="1=only run GPU NER/dep extraction and write --spacy_cache")
    ap.add_argument("--spacy_cache", type=str, default="", help="Path to pre-extracted NER/dep JSON cache")
    ap.add_argument("--use_stanza", type=int, default=1, help="For Vietnamese tasks: 1=use Stanza GPU dep parser")
    ap.add_argument("--vi_ner_model", type=str, default="NlpHUST/ner-vietnamese-electra-base")
    ap.add_argument("--max_workers", type=int, default=4, help="Concurrent samples during graph build")
    ap.add_argument("--max_agent_workers", type=int, default=12, help="Concurrent agents per sample")

    ap.add_argument("--window_size", type=int, default=0)
    ap.add_argument("--top_k_sem", type=int, default=6)
    ap.add_argument("--min_sim", type=float, default=0.35)

    return ap.parse_args()


def main():
    args = parse_args()
    if args.llm_model.strip():
        os.environ["LLM_MODEL"] = args.llm_model.strip()
    is_vi = args.task in ("vimqa", "viquad")
    print(
        f"Task: {args.task} (vi={is_vi}) | Split: {args.split} | kg_mode={args.kg_mode} "
        f"| use_llm={args.use_llm} | bidir={args.bidirectional_rel} | sem_qref={args.sem_qref} "
        f"| overwrite={args.overwrite} | extract_only={args.extract_only}"
    )

    ds_list = load_data_samples(
        task=args.task,
        split=args.split,
        start=args.start,
        end=args.end,
        max_samples=(args.limit if args.limit and args.limit > 0 else 10**9),
    )
    if args.limit is None or args.limit <= 0:
        args.limit = len(ds_list)

    # Mode A: GPU entity & relation pre-extraction BEFORE launching vLLM
    if args.extract_only:
        if not args.spacy_cache:
            raise ValueError("--extract_only 1 requires --spacy_cache <path.json>")
        valid_items = []
        for idx, sample in enumerate(ds_list[: args.limit]):
            q_norm = normalize_space(sample.get("question", ""))
            ctx = normalize_space(sample.get("context", "") or q_norm)
            if not q_norm:
                continue
            try:
                exid = int(str(sample.get("id", "")).strip())
            except Exception:
                exid = idx + 1
            valid_items.append((f"{exid}::{md5(q_norm)}", ctx))

        cache_out = {}
        texts = [ctx for _, ctx in valid_items]
        t_pure0 = time.time()

        if is_vi:
            from graph_build.vi_extract import VietnameseKGExtractor

            extractor = VietnameseKGExtractor(
                ner_model=args.vi_ner_model,
                use_stanza=bool(args.use_stanza),
            )
            results = extractor.extract_batch(texts, max_entities=800)
            for (ck, _), (ents_raw, inc_edges, triples) in zip(valid_items, results):
                cache_out[ck] = {
                    "ents_raw": ents_raw,
                    "inc_edges": [list(e) for e in inc_edges],
                    "triples_for_prompt": [list(t) for t in triples],
                }
        else:
            import spacy

            used_gpu = spacy.prefer_gpu()
            nlp = spacy.load("en_core_web_trf")
            print(f"[spaCy] en_core_web_trf loaded (gpu={used_gpu})")
            for (ck, _), doc in tqdm(
                zip(valid_items, nlp.pipe(texts, batch_size=8)),
                total=len(valid_items),
                desc="SpaCyExtract",
                unit="sample",
            ):
                ents_raw, inc_edges, triples = extract_entities_and_semantic_edges_from_doc(
                    doc, max_entities=800
                )
                cache_out[ck] = {
                    "ents_raw": ents_raw,
                    "inc_edges": [list(e) for e in inc_edges],
                    "triples_for_prompt": [list(t) for t in triples],
                }

        pure_sec = time.time() - t_pure0
        os.makedirs(os.path.dirname(os.path.abspath(args.spacy_cache)), exist_ok=True)
        with open(args.spacy_cache, "w", encoding="utf-8") as f:
            json.dump(cache_out, f, ensure_ascii=False)
        tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
        if tlog:
            with open(tlog, "a", encoding="utf-8") as tf:
                tf.write(
                    json.dumps(
                        {"stage": "phase1a_spacy", "pure_sec": round(pure_sec, 3), "n_items": len(cache_out)}
                    )
                    + "\n"
                )
        print(f"[OK] Saved {len(cache_out)} pre-extracted NER/dep records -> {args.spacy_cache} (pure={pure_sec:.2f}s)")
        return

    # Mode B: Full graph build (bypass extractor completely if --spacy_cache exists)
    spacy_cache = None
    nlp = None
    if args.spacy_cache and os.path.isfile(args.spacy_cache):
        with open(args.spacy_cache, "r", encoding="utf-8") as f:
            spacy_cache = json.load(f)
        print(f"[ExtractCache] Loaded {len(spacy_cache)} records from {args.spacy_cache}")
    elif not is_vi:
        import spacy

        nlp = spacy.load("en_core_web_trf")
        print("en_core_web_trf loaded")
    else:
        raise ValueError("Vietnamese tasks require pre-extracted --spacy_cache via --extract_only 1")

    # Embedder (loaded whenever --embed 1 OR --kg_mode zero_llm OR --sem_qref 1)
    embedder = None
    need_embedder = bool(args.embed) or (args.kg_mode == "zero_llm") or bool(args.sem_qref)
    if need_embedder:
        if args.embed_device != "auto":
            dev = args.embed_device
        elif torch.cuda.is_available():
            dev = "cuda"
        elif torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"

        embedder = HFBertEmbedder(
            model_name=args.embed_model,
            pooling=args.embed_pooling,
            max_length=args.embed_max_length,
            batch_size=args.embed_batch_size,
            device=dev,
        )
        print(f"[Info] Using HF Embedder: {args.embed_model} (pooling={args.embed_pooling}) on {dev}")

    agents = load_agents(getattr(args, "agents_cfg", None) or None)

    t_pure0 = time.time()
    process_dataset_parallel(
        ds_list,
        args,
        nlp,
        embedder,
        agents,
        max_workers=int(args.max_workers),
        spacy_cache=spacy_cache,
    )
    pure_sec = time.time() - t_pure0
    tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
    if tlog:
        with open(tlog, "a", encoding="utf-8") as tf:
            tf.write(
                json.dumps(
                    {
                        "stage": f"phase1b_kg_{args.kg_mode}",
                        "pure_sec": round(pure_sec, 3),
                        "n_items": len(ds_list[: args.limit]),
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
