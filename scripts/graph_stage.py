# -*- coding: utf-8 -*-
"""
The two graph steps of an upgrade run, each done once per dataset on one GPU:

  extract : entities and relations of every passage. English also writes the inputs of the original 24-call
            agent->entity selection, which the batch LLM runner then answers.
  inputs  : only those inputs, when the entities come from an earlier run.
  build   : the original and the upgraded graph of every question, embedded and saved for `router_cv.py`.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import torch

from agentrouter_train.batch_prompts import BASE_LLMS, REASON, agent_id
from graph_build.agents import ReplayLinkConnector, load_agents
from graph_build.builders import build_graph_qa
from graph_build.embedders import HFBertEmbedder
from graph_build.pyg_utils import _agent_rich_text, _entity_rich_text, embed_nodes, to_hetero
from graph_build.utils import normalize_space

E5 = "intfloat/multilingual-e5-base"
BERT = "bert-base-uncased"


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def graph_agents(llms):
    """The 24 original agents, plus the written-reasoning setting (and any added LLM) for the graphs that need no LLM call."""
    agents = load_agents(None)
    by_id = {a["id"]: a for a in agents}
    out = list(agents)
    for llm in llms:
        for setting in ("raw", REASON):
            aid = agent_id(llm, setting)
            if aid in by_id:
                continue
            like = dict(by_id[agent_id(llm if llm in BASE_LLMS else "qwen2p5_3b", "raw" if setting == "raw" else "cot")])
            like.update(id=aid, backbone_id=f"BACKBONE::{llm}")
            if setting == REASON:
                like["prompt"] = "You are a reasoning agent. Write the reasoning down first, then give the final answer."
            if llm not in BASE_LLMS:
                like["backbone_desc"] = f"Backbone: {llm}"
            out.append(like)
    return out


# --------------------------------------------------------------------------------------------------
# Step 1: entities and relations
# --------------------------------------------------------------------------------------------------
def extract(args):
    folder = os.path.join(args.work, args.task)
    questions = read_json(os.path.join(folder, "questions.json"))
    texts, slot = [], {}
    for q in questions:                                  # questions on the same passage share one extraction
        # Vietnamese keeps its paragraphs: the extractor needs the "Title:" lines, English keeps the original flat text.
        t = q["context"] if args.lang == "vi" else normalize_space(q["context"])
        if t not in slot:
            slot[t] = len(texts)
            texts.append(t)
        q["_slot"] = slot[t]

    t0 = time.time()
    if args.lang == "vi":
        from graph_build.vi_extract import VietnameseKGExtractor
        results = VietnameseKGExtractor(use_stanza=bool(args.use_stanza), batch_size=64).extract_batch(texts, max_entities=800)
    else:
        import spacy
        from graph_build.utils import extract_entities_and_semantic_edges_from_doc
        on_gpu = spacy.prefer_gpu()
        nlp = spacy.load("en_core_web_trf")
        print(f"[extract] spaCy on GPU: {on_gpu}", flush=True)
        results = [extract_entities_and_semantic_edges_from_doc(d, max_entities=800) for d in nlp.pipe(texts, batch_size=16)]
    print(f"[extract] {args.task}: {len(texts)} passages in {time.time()-t0:.0f}s", flush=True)

    write_json({q["qid"]: results[q["_slot"]] for q in questions}, os.path.join(folder, "extract.json"))

    if args.links:
        write_link_inputs(folder, questions, {q["qid"]: results[q["_slot"]] for q in questions})
    write_json({"seconds": round(time.time() - t0, 1), "passages": len(texts)}, os.path.join(folder, "extract.done"))


def write_link_inputs(folder, questions, extracted):
    """A dry pass through the graph builder records exactly what the original code would send to the LLM."""
    agents, inputs = load_agents(None), {}

    class Recorder:
        use_llm = True

        def __init__(self):
            self.seen = None

        def choose(self, agent, question, context, entity_names, entity_meta, **_):
            self.seen = dict(question=question, context=context, names=entity_names, meta=entity_meta)
            return []

    for q in questions:
        rec = Recorder()
        build_graph_qa(_sample(q), None, None, agents[:1], rec, preextracted=tuple(extracted[q["qid"]]), max_agent_workers=1)
        inputs[q["qid"]] = rec.seen
    write_json(inputs, os.path.join(folder, "link_inputs.json"))


def link_inputs(args):
    folder = os.path.join(args.work, args.task)
    write_link_inputs(folder, read_json(os.path.join(folder, "questions.json")), read_json(os.path.join(folder, "extract.json")))


def _sample(q):
    return {"id": q["id"], "question": q["question"], "context": q["context"], "answer": q["gold"]}


# --------------------------------------------------------------------------------------------------
# Step 2: graphs
# --------------------------------------------------------------------------------------------------
def warm(embedder, texts, role=""):
    """Encode every distinct text once, in big batches of similar length, instead of a few texts per graph."""
    todo = sorted({t for t in texts if str(t).strip()}, key=len)
    if todo:
        embedder.encode(todo, normalize_embeddings=True, role=role)


def read_replies(work, task, kind):
    out = {}
    folder = os.path.join(work, "answers")
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".jsonl") or name.startswith("."):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                if f'"kind": "{kind}"' not in line:
                    continue
                r = json.loads(line)
                if r["task"] == task and r["kind"] == kind:
                    out.setdefault(r["qid"], {})[r["set"]] = r["raw"]
    return out


def question_types(args, questions):
    from enrich_question_type_llm import _normalize_prediction, classify_question_heuristic
    if args.lang == "vi":
        return {q["qid"]: classify_question_heuristic(q["question"], task=args.task) for q in questions}
    if all(q.get("qtype") for q in questions):
        return {q["qid"]: q["qtype"] for q in questions}
    raw = read_replies(args.work, args.task, "qtype")
    return {q["qid"]: _normalize_prediction((raw.get(q["qid"]) or {}).get("qtype", "")) for q in questions}


def build(args):
    folder = os.path.join(args.work, args.task)
    questions = read_json(os.path.join(folder, "questions.json"))
    extracted = read_json(os.path.join(folder, "extract.json"))
    qtype = question_types(args, questions)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wide = graph_agents(args.llms.split(","))
    chosen = graph_agents(BASE_LLMS)                         # agents whose entities an LLM chose
    english = args.lang == "en"
    t0 = time.time()

    def pre(q):
        ents, inc, triples = extracted[q["qid"]]
        return ents, [tuple(e) for e in inc], [tuple(t) for t in triples]

    def finish(g, q, embedder, mode, struct, bidirectional):
        g["meta"]["example_id"] = int(q["id"])
        d = to_hetero(g, embed_nodes(embedder, g, embed_mode=mode), include_struct_feat=struct, add_bidirectional_rel=bidirectional)
        d.question_type = qtype[q["qid"]]
        d.qid = q["qid"]
        return d

    # --- Original graph. English: 24 LLM selections per question + BERT. Vietnamese: the same layout without LLM calls + E5.
    # --- With `links`, also the original graph with LLM selections + E5, which is the same in both languages.
    original_embedder = HFBertEmbedder(BERT if english else E5, pooling="mean", max_length=256, batch_size=256, device=device)
    upgraded_embedder = HFBertEmbedder(E5, pooling="mean", max_length=256, batch_size=256, device=device) if english else original_embedder
    for e in (original_embedder, upgraded_embedder):
        e.cache_limit = 10 ** 9

    ent_ids = [normalize_space(e["id"]) for q in questions for e in extracted[q["qid"]][0]]
    for e in {id(e): e for e in (original_embedder, upgraded_embedder)}.values():
        warm(e, ent_ids + [a["id"] for a in wide] + ["QUESTION::q"])
    typed = [e for q in questions for e in extracted[q["qid"]][0] if e.get("type") != "REL"]
    warm(upgraded_embedder, [normalize_space(q["question"]) for q in questions], role="query")
    warm(upgraded_embedder, [_entity_rich_text(e) for q in questions for e in extracted[q["qid"]][0]]
         + [f"{e.get('type', 'ENT')}: {normalize_space(e['id'])}" for e in typed]
         + [normalize_space(e["id"]) for e in typed] + [_agent_rich_text(a) for a in wide], role="passage")
    print(f"[build] {args.task}: texts embedded in {time.time()-t0:.0f}s", flush=True)

    replies = read_replies(args.work, args.task, "links") if args.links else {}
    original, original_e5, formula, upgraded, missing = [], [], [], [], 0
    for q in questions:
        if args.links:
            got = replies.get(q["qid"], {})
            missing += 24 - len(got)
            # The request names the LLM, the role and the strategy of the agent. The written-reasoning agents share all
            # three with `cot`, so asking for them again would send the same text.
            got.update({agent_id(b, REASON): got[agent_id(b, "cot")] for b in BASE_LLMS if agent_id(b, "cot") in got})

            def replayed():
                return build_graph_qa(_sample(q), None, None, chosen, ReplayLinkConnector(got), preextracted=pre(q), max_agent_workers=1)
            original_e5.append(finish(replayed(), q, upgraded_embedder, "id_only", False, False))
        if english:
            g = replayed()
            f = build_graph_qa(_sample(q), None, original_embedder, wide, None, preextracted=pre(q), kg_mode="zero_llm")
            formula.append(finish(f, q, original_embedder, "id_only", False, False))
        else:
            g = build_graph_qa(_sample(q), None, original_embedder, wide, None, preextracted=pre(q), kg_mode="zero_llm")
        original.append(finish(g, q, original_embedder, "id_only", False, False))
        g = build_graph_qa(_sample(q), None, upgraded_embedder, wide, None, preextracted=pre(q),
                           kg_mode="zero_llm", bidirectional_rel=True, sem_qref=True)
        upgraded.append(finish(g, q, upgraded_embedder, "rich", True, True))
    os.makedirs(args.graphs, exist_ok=True)
    torch.save(original, os.path.join(args.graphs, f"{args.task}_original.pt"))
    torch.save(upgraded, os.path.join(args.graphs, f"{args.task}_upgraded.pt"))
    if formula:
        torch.save(formula, os.path.join(args.graphs, f"{args.task}_original_formula.pt"))
    if original_e5:
        torch.save(original_e5, os.path.join(args.graphs, f"{args.task}_original_e5.pt"))
    write_json({"seconds": round(time.time() - t0, 1), "questions": len(questions), "missing_link_replies": missing},
               os.path.join(folder, "build.done"))
    print(f"[build] {args.task}: {len(questions)} questions, {2 + bool(original_e5) + bool(formula)} graphs each, in {time.time()-t0:.0f}s"
          + (f" ({missing} link replies missing, filled by the fallback rule)" if missing else ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["extract", "inputs", "build"])
    p.add_argument("--work", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--lang", required=True, choices=["en", "vi"])
    p.add_argument("--links", type=int, default=0, help="1 = original graph with 24 LLM selections per question")
    p.add_argument("--llms", default=",".join(BASE_LLMS))
    p.add_argument("--graphs", default="/tmp/graphs")
    p.add_argument("--use_stanza", type=int, default=1)
    a = p.parse_args()
    {"extract": extract, "inputs": link_inputs, "build": build}[a.step](a)
