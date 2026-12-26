# -*- coding: utf-8 -*-
import os, json, torch, asyncio
from typing import Any
from tqdm import tqdm

from .agents import AgentLLMConnector
from .utils import md5, normalize_space
from .pyg_utils import embed_nodes, to_hetero
from .builders import build_graph_qa

from concurrent.futures import ThreadPoolExecutor, as_completed



# ----------------- Utility functions -----------------
def _is_hf_dataset(obj):
    try:
        from datasets import Dataset
        return isinstance(obj, Dataset)
    except Exception:
        return False


def _take_first_n(ds, n):
    if _is_hf_dataset(ds):
        return ds.select(range(n))
    return ds[:n]


def _materialize(ds_obj):
    if _is_hf_dataset(ds_obj):
        return [ds_obj[i] for i in range(len(ds_obj))]
    return list(ds_obj)


# ----------------- Single-sample graph construction (synchronous) -----------------
def _build_one_sample(sample, args, nlp, embedder, agents, preextracted=None, replica_idx=None):
    """Returns (graph_json, hetero_data)"""
    kg_mode = str(getattr(args, "kg_mode", "llm") or "llm").strip().lower()
    use_llm_flag = (kg_mode != "zero_llm") and bool(getattr(args, "use_llm", 1))
    llm_connector = AgentLLMConnector(
        use_llm=use_llm_flag,
        temperature=float(getattr(args, "llm_temp", 0.0)),
        max_tokens=int(getattr(args, "llm_max_tokens", 400)),
    )
    g = build_graph_qa(
        sample, nlp, embedder, agents, llm_connector,
        window_size=getattr(args, "window_size", 0),
        top_k_sem=getattr(args, "top_k_sem", 6),
        min_sim=getattr(args, "min_sim", 0.35),
        preextracted=preextracted,
        max_agent_workers=int(getattr(args, "max_agent_workers", 12)),
        replica_idx=replica_idx,
        kg_mode=kg_mode,
        fix_kg_llm=bool(getattr(args, "fix_kg_llm", 0)),
        bidirectional_rel=bool(getattr(args, "bidirectional_rel", 0)),
        sem_qref=bool(getattr(args, "sem_qref", 0)),
    )
    if g is None:
        return None, None
    g.setdefault("meta", {})["use_llm"] = bool(llm_connector.use_llm)
    g["meta"]["kg_mode"] = kg_mode

    embed_mode = str(getattr(args, "embed_mode", "id_only") or "id_only")
    include_struct = bool(getattr(args, "include_struct_feat", 0))
    bidir_rel = bool(getattr(args, "bidirectional_rel", 0))
    emb_map = embed_nodes(
        embedder if getattr(args, "embed", 1) else None,
        g,
        dim_hash=getattr(args, "hash_dim", 256),
        embed_mode=embed_mode,
    )
    hetero = to_hetero(
        g, emb_map,
        include_struct_feat=include_struct,
        add_bidirectional_rel=bidir_rel,
    )
    return g, hetero


 
def process_dataset_parallel(ds, args, nlp, embedder, agents, max_workers: int = 4, spacy_cache: dict = None):
    """
    Parallel version: use a thread pool to build graphs concurrently.
    When `spacy_cache` is supplied (from GPU pre-extraction), spaCy is bypassed entirely.
    Each sample pins its 24 agent calls to a single DP replica (`replica_idx=idx`) for max prefix-cache hits.
    In `kg_mode == "zero_llm"`, runs with `max_workers=1` so the shared GPU embedder is thread-safe and fast.
    """
    os.makedirs(args.out_json, exist_ok=True)
    graphs = []  # store (exid, data_obj) pairs
    kept = 0

    kg_mode = str(getattr(args, "kg_mode", "llm") or "llm").strip().lower()
    if kg_mode == "zero_llm":
        max_workers = 1

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}, kg_mode = {kg_mode}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    embed_mode = str(getattr(args, "embed_mode", "id_only") or "id_only")
    include_struct = bool(getattr(args, "include_struct_feat", 0))
    bidir_rel = bool(getattr(args, "bidirectional_rel", 0))

    def worker(idx, sample):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1  # fallback
        q_norm = normalize_space(sample.get("question", ""))
        seq = f"{exid:06d}"
        existing_path = os.path.join(args.out_json, f"{seq}_{md5(q_norm)}.graph.json")
        overwrite = bool(getattr(args, "overwrite", 0))
        want_llm = (kg_mode != "zero_llm") and bool(getattr(args, "use_llm", 1))
        if (not overwrite) and q_norm and os.path.isfile(existing_path):
            with open(existing_path, "r", encoding="utf-8") as rf:
                g = json.load(rf)
            prev_meta = g.get("meta", {})
            prev_llm = prev_meta.get("use_llm", None)
            prev_mode = prev_meta.get("kg_mode", "llm")
            if (prev_mode == kg_mode) and ((not want_llm) or (prev_llm is True)):
                emb_map = embed_nodes(
                    embedder if getattr(args, "embed", 1) else None,
                    g,
                    dim_hash=getattr(args, "hash_dim", 256),
                    embed_mode=embed_mode,
                )
                data_obj = to_hetero(
                    g, emb_map,
                    include_struct_feat=include_struct,
                    add_bidirectional_rel=bidir_rel,
                )
                return idx, exid, g, data_obj
        preextracted = None
        if spacy_cache is not None:
            ck = f"{exid}::{md5(q_norm)}"
            cached_sp = spacy_cache.get(ck) or spacy_cache.get(str(exid))
            if cached_sp is not None:
                preextracted = (
                    cached_sp.get("ents_raw", []),
                    [tuple(e) for e in cached_sp.get("inc_edges", [])],
                    [tuple(t) for t in cached_sp.get("triples_for_prompt", [])],
                )
        g, data_obj = _build_one_sample(
            sample, args, nlp, embedder, agents,
            preextracted=preextracted,
            replica_idx=idx,
        )
        return idx, exid, g, data_obj

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker, i, s): i for i, s in enumerate(samples)}
        pbar = tqdm(total=len(futures), desc="BuildGraphs", unit="sample")

        for fut in as_completed(futures):
            try:
                idx, exid, g, data_obj = fut.result()
                if g is None:
                    pbar.update(1)
                    continue

                # Write JSON
                g.setdefault("meta", {})
                g["meta"]["example_id"] = int(exid)
                seq = f"{exid:06d}"
                fname = f"{seq}_{md5(g['question'])}.graph.json"
                tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
                dst = os.path.join(args.out_json, fname)
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(g, f, ensure_ascii=False)
                os.replace(tmp, dst)

                # Attach example_id to PyG Data
                try:
                    data_obj.example_id = int(exid)
                except Exception:
                    pass

                graphs.append((exid, data_obj))
                kept += 1
            except Exception as e:
                print("Error while processing sample:", e)

            pbar.update(1)

        pbar.close()

    # === Sort by id before saving ===
    graphs.sort(key=lambda x: x[0])
    graphs_in_order = [obj for _, obj in graphs]

    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")


# ----------------- Async concurrent entry -----------------
async def process_dataset(ds, args, nlp, embedder, agents):
    os.makedirs(args.out_json, exist_ok=True)
    graphs, kept = [], 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    # Added: concurrency and thread pool limits (can be passed via CLI)
    max_concurrency = int(getattr(args, "max_concurrency", 8))   # controls number of concurrent workers
    max_workers     = int(getattr(args, "max_workers", max_concurrency))  # controls thread pool size
    sem = asyncio.Semaphore(max_concurrency)
    executor = ThreadPoolExecutor(max_workers=max_workers)

    async def worker(idx, sample):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1

        # Key: rate limiting
        async with sem:
            loop = asyncio.get_running_loop()
            # Run the entire single-sample build in thread pool (keeps original synchronous implementation)
            g, data_obj = await loop.run_in_executor(
                executor, _build_one_sample, sample, args, nlp, embedder, agents
            )
            return idx, exid, g, data_obj

    tasks = [asyncio.create_task(worker(i, s)) for i, s in enumerate(samples)]
    pbar = tqdm(total=len(tasks), desc="BuildGraphs", unit="sample")

    for fut in asyncio.as_completed(tasks):
        try:
            idx, exid, g, data_obj = await fut
            if g is None:
                pbar.update(1); continue

            g.setdefault("meta", {}); g["meta"]["example_id"] = int(exid)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)

            os.replace(tmp, dst)

            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass

            graphs.append((exid, data_obj))
            kept += 1
        except Exception as e:
            print("Error while processing sample:", e)
        pbar.update(1)

    pbar.close()
    graphs.sort(key=lambda x: x[0])
    graphs_in_order = [obj for _, obj in graphs]
    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")


# ----------------- Sequential run entry -----------------
def process_dataset(ds, args, nlp, embedder, agents):
    os.makedirs(args.out_json, exist_ok=True)
    graphs = []     # store (exid, data_obj) pairs
    kept = 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    pbar = tqdm(total=len(samples), desc="BuildGraphs", unit="sample")

    for idx, sample in enumerate(samples):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1  # fallback

        try:
            g, data_obj = _build_one_sample(sample, args, nlp, embedder, agents)
            if g is None:
                pbar.update(1)
                continue

            # Write example_id into JSON
            g.setdefault("meta", {})
            g["meta"]["example_id"] = int(exid)

            # JSON files named by id (files will naturally sort numerically)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)
            os.replace(tmp, dst)

            # Also write id into data_obj for tracing/resorting after loading
            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass

            # Save as (exid, data_obj)
            graphs.append((exid, data_obj))
            kept += 1
        except Exception as e:
            print("Error while processing sample:", e)

        pbar.update(1)

    pbar.close()

    # === Sort by id before saving ===
    graphs.sort(key=lambda x: x[0])                 # x = (exid, data_obj)
    graphs_in_order = [obj for _, obj in graphs]    # only take data_obj; order is by id

    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")
