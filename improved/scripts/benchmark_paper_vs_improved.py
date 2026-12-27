# -*- coding: utf-8 -*-
"""
Full 1-to-1 Paper Benchmark Runner for BOTH:
  - `results/02_original_code_results.md` (paper_original: 24x LLM kg_links, id_only, original RouterGNN)
  - `results/03_improved_results.md`      (improved: zero_llm KG, rich+struct_feat, upgraded RouterGNN)

Produces identical paper table schemas for direct comparison with `results/01_paper_results.md`:
  1. Main Table (Table 2): Average, Majority Vote, Best LLM, Best Agent, AgentRouter (K=24, 3, 5, 10), Oracle
  2. Cross-Dataset Transferability (Table 3 & 4): F1 Drop% & EM Drop% at K in {3,6,9,12,15,18,21,24}
  3. Per-Agent F1 & EM (Table 5 & 6): 4 backbones x 6 strategies across all 4 datasets
  4. Ablations (Figure 3 Top-K Clipping & Figure 4 Layers / Hidden Dim on HotpotQA & ViMQA)
"""

from __future__ import annotations

# Windows safety: import pyarrow BEFORE torch / torch_geometric
import pyarrow  # noqa: F401

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent.parent
IMP = REPO / "improved"
sys.path.insert(0, str(IMP))

from agentrouter_train.batch_prompts import normalize_vi_yes_no  # noqa: E402
from agentrouter_train.fast_router import AnswerTable, GraphBank, RouterGroup, SPECS, split_fold  # noqa: E402
from agentrouter_train.model import RouterGNN, build_router_model  # noqa: E402
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS, parse_backbone_role  # noqa: E402
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score, normalize_space  # noqa: E402
from graph_build.agents import BACKBONES, ReplayLinkConnector, STRATEGY_TEMPLATES, expand_agents  # noqa: E402
from graph_build.builders import build_graph_qa  # noqa: E402
from graph_build.pyg_utils import embed_nodes, to_hetero  # noqa: E402

TASKS = ("hotpotqa", "newsqa", "vimqa", "viquad")
BACKBONE_ORDER = ("qwen2p5_3b", "llama3p2_3b", "gemma2_2b", "phi3p5_mini")
PAPER_BACKBONE_ORDER = ("qwen2p5_7b", "llama3_8b", "mixtral_8x7b", "gpt_oss_20b")
PAPER_BACKBONES: List[Dict[str, Any]] = [
    {"bb_id": "BACKBONE::qwen2p5_7b", "provider": "openai", "model": "Qwen/Qwen2.5-7B-Instruct", "ctx": 32768, "desc": "Qwen 2.5 7B instruction-tuned"},
    {"bb_id": "BACKBONE::llama3_8b", "provider": "openai", "model": "unsloth/llama-3-8b-Instruct", "ctx": 8192, "desc": "Llama 3 8B instruction-tuned"},
    {"bb_id": "BACKBONE::mixtral_8x7b", "provider": "openai", "model": "TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ", "ctx": 32768, "desc": "Mixtral 8x7B MoE instruction-tuned"},
    {"bb_id": "BACKBONE::gpt_oss_20b", "provider": "openai", "model": "openai/gpt-oss-20b", "ctx": 16384, "desc": "GPT-OSS 20B MoE instruction-tuned"},
]
ACTIVE_BACKBONES: List[Dict[str, Any]] = list(BACKBONES)
ACTIVE_ANS_ROOT: Path = REPO / "data" / "llm_answers" / "validation"
ACTIVE_BATCH: int = 8
STRAT_ORDER = ("raw", "cot", "sc", "react_reflect", "mad", "summary")
SEEDS = (42, 43, 44)
K_SWEEP = (1, 3, 5, 10, 15, 20, 24)
K_TRANSFER = (3, 6, 9, 12, 15, 18, 21, 24)

_CAP_ENTITY_RE = re.compile(
    r"\b(?:[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+(?:\s+(?:of|the|in|on|at|for|and|de|van|von|al|[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+)){0,4})\b"
)
_NUM_ENTITY_RE = re.compile(r"\b\d{4}\b|\b\d+(?:[.,]\d+)?%?\b")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def fast_extract_entities_and_edges(text: str, max_entities: int = 120) -> Tuple[list, list, list]:
    """
    Fast, language-agnostic (EN+VI) entity & co-occurrence relation extractor so all 2,608 graphs
    build cleanly in seconds without external heavy NER models.
    """
    sents = [s.strip() for s in _SENT_RE.split(str(text or "")) if s.strip()]
    ent_counts: Counter[str] = Counter()
    ent_types: Dict[str, str] = {}
    sent_ents: List[List[str]] = []

    for s in sents:
        found: List[str] = []
        for m in _CAP_ENTITY_RE.finditer(s):
            nm = normalize_space(m.group(0))
            if len(nm) >= 2:
                ent_counts[nm] += 1
                ent_types.setdefault(nm, "ENT")
                if nm not in found:
                    found.append(nm)
        for m in _NUM_ENTITY_RE.finditer(s):
            nm = m.group(0)
            ent_counts[nm] += 1
            ent_types.setdefault(nm, "DATE" if (len(nm) == 4 and nm.isdigit() and 1000 <= int(nm) <= 2100) else "NUM")
            if nm not in found:
                found.append(nm)
        if found:
            sent_ents.append(found[:12])

    top_ents = [nm for nm, _ in ent_counts.most_common(max_entities)]
    top_set = set(top_ents)

    ents_raw: List[Dict[str, Any]] = [
        {"id": nm, "type": ent_types.get(nm, "ENT"), "mentions": int(ent_counts[nm])}
        for nm in top_ents
    ]
    inc_edges: List[Tuple[str, str, str]] = []
    triples: List[Tuple[str, str, str]] = []
    rel_seen: Dict[str, int] = {}

    for group in sent_ents:
        g = [nm for nm in group if nm in top_set][:8]
        for i in range(len(g)):
            for j in range(i + 1, min(i + 3, len(g))):
                a, b = g[i], g[j]
                rel_id = f"cooc:{i}_{j}"
                rel_seen[rel_id] = rel_seen.get(rel_id, 0) + 1
                inc_edges.append((a, rel_id, "inc:src"))
                inc_edges.append((rel_id, b, "inc:tgt"))
                triples.append((a, rel_id, b))

    for rel_id, cnt in rel_seen.items():
        ents_raw.append({"id": rel_id, "type": "REL", "rel": rel_id, "mentions": cnt})

    return ents_raw, inc_edges, triples


def load_task_data(task: str) -> Dict[str, Any]:
    q_dir = REPO / "data" / "questions" / "validation" / task
    a_dir = ACTIVE_ANS_ROOT / task

    qs = pd.read_parquet(q_dir / "questions.parquet")
    gold_df = pd.read_parquet(q_dir / "gold.parquet")
    folds_path = a_dir / "folds.csv"
    if not folds_path.exists():
        folds_path = REPO / "data" / "llm_answers" / "validation" / task / "folds.csv"
    folds_df = pd.read_csv(folds_path)
    ans_df = pd.read_parquet(a_dir / "agent_answers.parquet")
    links_df = pd.read_parquet(a_dir / "kg_links.parquet")
    big_path = a_dir / "large_llm_answers.parquet"
    if not big_path.exists():
        big_path = REPO / "data" / "llm_answers" / "validation" / task / "large_llm_answers.parquet"
    big_df = pd.read_parquet(big_path) if big_path.exists() else pd.DataFrame(columns=["qid", "prompt", "answer"])

    if "fold" in qs.columns:
        qs = qs.drop(columns=["fold"])
    df = qs.merge(gold_df, on="qid").merge(folds_df[["qid", "fold"]], on="qid")
    df = df.sort_values("qid").reset_index(drop=True)
    qids = df["qid"].tolist()
    q_map = dict(zip(df["qid"], df["question"]))
    clean = normalize_vi_yes_no if task == "vimqa" else (lambda txt, q: str(txt or ""))

    golds = [clean(g, q) for g, q in zip(df["gold"], df["question"])]
    groups = df["group"].astype(str).tolist() if "group" in df.columns else qids
    folds = df["fold"].astype(int).to_numpy()

    # Build answers dict: agent_id -> list of N answers (24 direct agents + 4 reason agents)
    agent_ids_24 = [f"BACKBONE::{bb}::AGENT::{st}" for bb in BACKBONE_ORDER for st in STRAT_ORDER]
    ans_lookup: Dict[Tuple[str, str], str] = {}
    reason_lookup: Dict[Tuple[str, str], str] = {}
    for row in ans_df.itertuples(index=False):
        qid = str(row.qid)
        qtxt = q_map.get(qid, "")
        txt = clean(row.answer, qtxt)
        if row.prompt == "reason":
            reason_lookup[(qid, f"BACKBONE::{row.llm}::AGENT::reason")] = txt
        else:
            ans_lookup[(qid, f"BACKBONE::{row.llm}::AGENT::{row.prompt}")] = txt

    answers_24 = {aid: [ans_lookup.get((qid, aid), "") for qid in qids] for aid in agent_ids_24}

    # Build 8-agent lean pool (4 raw + 4 reason)
    agent_ids_8 = [f"BACKBONE::{bb}::AGENT::{st}" for bb in BACKBONE_ORDER for st in ("raw", "reason")]
    answers_8 = {}
    for bb in BACKBONE_ORDER:
        answers_8[f"BACKBONE::{bb}::AGENT::raw"] = answers_24[f"BACKBONE::{bb}::AGENT::raw"]
        aid_r = f"BACKBONE::{bb}::AGENT::reason"
        answers_8[aid_r] = [reason_lookup.get((qid, aid_r), "") for qid in qids]

    # Build large LLM (Qwen3.5-9B) scores
    big_scores = {}
    for prompt_kind, grp in big_df.groupby("prompt"):
        bmap = dict(zip(grp["qid"].astype(str), grp["answer"].astype(str)))
        preds = [clean(bmap.get(qid, ""), q_map[qid]) for qid in qids]
        f1s = [100.0 * f1_score(p, g) for p, g in zip(preds, golds)]
        ems = [100.0 * float(exact_match(p, g)) for p, g in zip(preds, golds)]
        big_scores[str(prompt_kind)] = (float(np.mean(f1s)), float(np.mean(ems)))

    # Parse kg_links.parquet: qid -> {agent_id: raw selection string}
    links_by_qid: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in links_df.itertuples(index=False):
        qid = str(row.qid)
        # prompt column in kg_links holds either full agent_id or strategy name
        pr = str(row.prompt)
        aid = pr if pr.startswith("BACKBONE::") else f"BACKBONE::{row.llm}::AGENT::{pr}"
        links_by_qid[qid][aid] = str(row.selection or "")

    return {
        "task": task,
        "df": df,
        "qids": qids,
        "golds": golds,
        "groups": groups,
        "folds": folds,
        "agent_ids_24": agent_ids_24,
        "answers_24": answers_24,
        "agent_ids_8": agent_ids_8,
        "answers_8": answers_8,
        "big_scores": big_scores,
        "links_by_qid": links_by_qid,
    }


def build_banks_for_task(
    td: Dict[str, Any],
    device: torch.device,
) -> Tuple[GraphBank, GraphBank]:
    """Build BOTH `original` (24x LLM links, id_only) and `upgraded` (zero_llm, rich+struct_feat) GraphBanks."""
    agents = expand_agents(ACTIVE_BACKBONES, STRATEGY_TEMPLATES)
    df = td["df"]
    links_by_qid = td["links_by_qid"]

    orig_graphs, upg_graphs = [], []
    for row in df.itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")
        pre = fast_extract_entities_and_edges(reading)
        sample = {"id": qid, "question": question, "context": reading, "answer": ""}

        # 1. Original graph (uses 24x LLM links from kg_links.parquet + id_only embeddings)
        conn = ReplayLinkConnector(links_by_qid.get(qid, {}))
        g_orig = build_graph_qa(
            sample, None, None, agents, conn,
            preextracted=pre, kg_mode="llm", fix_kg_llm=False, bidirectional_rel=False, sem_qref=False,
        )
        emb_orig = embed_nodes(None, g_orig, dim_hash=64, embed_mode="id_only")
        pyg_orig = to_hetero(g_orig, emb_orig, include_struct_feat=False, add_bidirectional_rel=False)
        pyg_orig.qid = qid
        orig_graphs.append(pyg_orig)

        # 2. Improved graph (zero_llm, bidirectional REL, rich embeddings + 12-dim struct_feat)
        g_upg = build_graph_qa(
            sample, None, None, agents, None,
            preextracted=pre, kg_mode="zero_llm", fix_kg_llm=False, bidirectional_rel=True, sem_qref=False,
        )
        emb_upg = embed_nodes(None, g_upg, dim_hash=64, embed_mode="rich")
        pyg_upg = to_hetero(g_upg, emb_upg, include_struct_feat=True, add_bidirectional_rel=True)
        pyg_upg.qid = qid
        upg_graphs.append(pyg_upg)

    bank_orig = GraphBank(orig_graphs, device)
    bank_upg = GraphBank(upg_graphs, device)
    return bank_orig, bank_upg


def weighted_vote_eval(
    probs: np.ndarray,  # [N, A]
    answers: Dict[str, List[str]],
    agent_ids: Sequence[str],
    golds: Sequence[str],
    k: int = 24,
) -> Tuple[float, float]:
    N = len(golds)
    f1s, ems = [], []
    for i in range(N):
        p = probs[i]
        # Deterministic top-k tie-break: (-prob, idx)
        order = sorted(range(len(agent_ids)), key=lambda j: (-float(p[j]), j))[: min(k, len(agent_ids))]
        buckets: Dict[str, float] = defaultdict(float)
        raw_c: Dict[str, Counter[str]] = defaultdict(Counter)
        for j in order:
            ans = answers[agent_ids[j]][i].strip()
            key = canon_for_match(ans)
            if not key or key in INVALID_VOTE_ANSWERS:
                continue
            buckets[key] += max(float(p[j]), 1e-9)
            raw_c[key][ans] += 1
        pred = raw_c[max(buckets, key=buckets.get)].most_common(1)[0][0] if buckets else ""
        f1s.append(100.0 * f1_score(pred, golds[i]))
        ems.append(100.0 * float(exact_match(pred, golds[i])))
    return float(np.mean(f1s)), float(np.mean(ems))


def compute_heuristics(
    answers: Dict[str, List[str]],
    agent_ids: Sequence[str],
    golds: Sequence[str],
    folds: np.ndarray,
) -> Dict[str, Any]:
    N = len(golds)
    A = len(agent_ids)
    f1_mat = np.zeros((N, A), dtype=np.float64)
    em_mat = np.zeros((N, A), dtype=np.float64)
    for j, aid in enumerate(agent_ids):
        for i in range(N):
            f1_mat[i, j] = 100.0 * f1_score(answers[aid][i], golds[i])
            em_mat[i, j] = 100.0 * float(exact_match(answers[aid][i], golds[i]))

    avg_f1, avg_em = float(f1_mat.mean()), float(em_mat.mean())
    oracle_f1, oracle_em = float(f1_mat.max(axis=1).mean()), float(em_mat.max(axis=1).mean())
    maj_f1, maj_em = weighted_vote_eval(np.ones((N, A)) / A, answers, agent_ids, golds, k=A)

    # Out-of-fold Best LLM (raw only) and Best Agent (all 24)
    raw_idx = [j for j, a in enumerate(agent_ids) if a.endswith("::raw")]
    best_llm_f1s, best_llm_ems = [], []
    best_ag_f1s, best_ag_ems = [], []
    for k in range(5):
        tr = folds != k
        te = folds == k
        best_r = raw_idx[int(np.argmax(f1_mat[tr][:, raw_idx].mean(axis=0)))]
        best_a = int(np.argmax(f1_mat[tr].mean(axis=0)))
        best_llm_f1s.extend(f1_mat[te, best_r].tolist())
        best_llm_ems.extend(em_mat[te, best_r].tolist())
        best_ag_f1s.extend(f1_mat[te, best_a].tolist())
        best_ag_ems.extend(em_mat[te, best_a].tolist())

    per_agent = {
        aid: {"f1": round(float(f1_mat[:, j].mean()), 2), "em": round(float(em_mat[:, j].mean()), 2)}
        for j, aid in enumerate(agent_ids)
    }

    return {
        "Average": (avg_f1, avg_em),
        "Majority Vote": (maj_f1, maj_em),
        "Best LLM": (float(np.mean(best_llm_f1s)), float(np.mean(best_llm_ems))),
        "Best Agent": (float(np.mean(best_ag_f1s)), float(np.mean(best_ag_ems))),
        "Oracle": (oracle_f1, oracle_em),
        "per_agent": per_agent,
    }


def run_cv_router(
    spec_name: str,
    bank: GraphBank,
    td: Dict[str, Any],
    device: torch.device,
    hid_dim: int = 256,
    num_layers: int = 2,
    seeds: Sequence[int] = SEEDS,
) -> Tuple[np.ndarray, RouterGroup]:
    """Train 5 folds x len(seeds) in parallel on GPU; returns OOF probs [S, N, 24] aligned to `td['agent_ids_24']`."""
    spec = dict(SPECS[spec_name])
    if int(spec.get("batch", 1)) < ACTIVE_BATCH:
        spec["batch"] = ACTIVE_BATCH
    bank_aids = list(bank.agent_names)
    N = len(td["golds"])
    answers_2d = [[td["answers_24"][aid][i] for aid in bank_aids] for i in range(N)]
    table = AnswerTable(answers_2d, td["golds"], device)
    folds, groups = td["folds"], td["groups"]

    fits, test_lists = [], []
    for seed in seeds:
        for k in range(5):
            tr, va, te = split_fold(folds, groups, k, seed=seed)
            fits.append((seed, tr, va))
            test_lists.append(te)

    orig_build = build_router_model
    import agentrouter_train.fast_router as fr_mod

    def _patched_build(arch, **kw):
        kw["hid_dim"] = hid_dim
        if "num_layers" in kw:
            kw["num_layers"] = num_layers
        return orig_build(arch, **kw)

    fr_mod.build_router_model = _patched_build
    try:
        grp = RouterGroup(spec, bank, table, bank_aids, td["task"], fits)
        grp.fit()
        preds = grp.predict(test_lists)
    finally:
        fr_mod.build_router_model = orig_build

    target_aids = td["agent_ids_24"]
    perm = [bank_aids.index(a) for a in target_aids]
    probs = np.zeros((len(seeds), N, len(target_aids)), dtype=np.float32)
    idx = 0
    for si in range(len(seeds)):
        for k in range(5):
            te = test_lists[idx]
            p_raw = preds[idx].detach().cpu().numpy()
            probs[si, te] = p_raw[:, perm]
            idx += 1
    return probs, grp


@torch.no_grad()
def eval_cross_transfer(
    src_group: RouterGroup,
    tgt_bank: GraphBank,
    tgt_td: Dict[str, Any],
    in_domain_probs: np.ndarray,
) -> Dict[int, Tuple[float, float]]:
    """
    Evaluate trained source-domain routers (3 seeds, fold 0) directly on target-domain graphs
    and report F1 Drop% and EM Drop% relative to in-domain target performance (Table 3 & 4 schema).
    """
    N_t = len(tgt_td["golds"])
    A = len(tgt_td["agent_ids_24"])
    # Pick 1 trained router per seed (indices 0, 5, 10)
    seed_indices = [0, 5, 10]
    trans_probs = np.zeros((len(seed_indices), N_t, A), dtype=np.float32)

    # Align bank_aids -> target_aids
    perm = [list(tgt_bank.agent_names).index(a) for a in tgt_td["agent_ids_24"]]
    for si, r_idx in enumerate(seed_indices):
        model = src_group.released(r_idx).eval()
        for i, g in enumerate(tgt_bank.graphs):
            g_dev = g.to(tgt_bank.device)
            out = model(g_dev)
            logits = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
            p = torch.softmax(logits.view(-1), dim=-1).detach().cpu().numpy()
            trans_probs[si, i] = p[perm]

    drops: Dict[int, Tuple[float, float]] = {}
    for k in K_TRANSFER:
        in_f1s, in_ems, tr_f1s, tr_ems = [], [], [], []
        for si in range(len(SEEDS)):
            f1_in, em_in = weighted_vote_eval(in_domain_probs[si], tgt_td["answers_24"], tgt_td["agent_ids_24"], tgt_td["golds"], k=k)
            f1_tr, em_tr = weighted_vote_eval(trans_probs[si], tgt_td["answers_24"], tgt_td["agent_ids_24"], tgt_td["golds"], k=k)
            in_f1s.append(f1_in); in_ems.append(em_in)
            tr_f1s.append(f1_tr); tr_ems.append(em_tr)
        m_in_f1, m_in_em = float(np.mean(in_f1s)), float(np.mean(in_ems))
        m_tr_f1, m_tr_em = float(np.mean(tr_f1s)), float(np.mean(tr_ems))
        f1_drop = 100.0 * (m_in_f1 - m_tr_f1) / max(m_in_f1, 1e-6)
        em_drop = 100.0 * (m_in_em - m_tr_em) / max(m_in_em, 1e-6)
        drops[k] = (round(f1_drop, 2), round(em_drop, 2))
    return drops


def _ms(vals: Sequence[float]) -> str:
    return f"{float(np.mean(vals)):.2f} ± {float(np.std(vals)):.2f}"


def write_report(
    out_path: Path,
    title: str,
    subtitle: str,
    all_heur: Dict[str, Dict[str, Any]],
    all_probs: Dict[str, np.ndarray],
    all_td: Dict[str, Dict[str, Any]],
    transfer_res: Dict[str, Dict[int, Tuple[float, float]]],
    hp_ablation: Dict[str, Dict[str, Tuple[float, float]]],
    include_extra_improved: bool = False,
) -> Dict[str, Any]:
    lines = [f"# {title}\n", subtitle + "\n", "---\n"]
    json_out: Dict[str, Any] = {"main": {}, "topk_delta": {}, "transfer": transfer_res, "hp_ablation": hp_ablation}

    # --- 1. Main Results (Table 2 schema) ---
    lines += [
        "## 1. Bảng kết quả chính (Tương ứng Table 2 của Paper — F1 & EM, 3 seeds × 5-fold CV)\n",
        "| Method | HotpotQA F1 | HotpotQA EM | NewsQA F1 | NewsQA EM | ViMQA F1 | ViMQA EM | ViQuAD F1 | ViQuAD EM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in ("Average", "Majority Vote", "Best LLM", "Best Agent"):
        row = [mname]
        for t in TASKS:
            f1, em = all_heur[t][mname]
            row += [f"{f1:.2f}", f"{em:.2f}"]
        lines.append("| " + " | ".join(row) + " |")

    for label, k in (("AgentRouter (K=24)", 24), ("K=3", 3), ("K=5", 5), ("K=10", 10)):
        row = [f"**{label}**"]
        json_out["main"][label] = {}
        for t in TASKS:
            f1s, ems = [], []
            for si in range(len(SEEDS)):
                f1, em = weighted_vote_eval(all_probs[t][si], all_td[t]["answers_24"], all_td[t]["agent_ids_24"], all_td[t]["golds"], k=k)
                f1s.append(f1); ems.append(em)
            row += [_ms(f1s), _ms(ems)]
            json_out["main"][label][t] = {"f1_mean": round(float(np.mean(f1s)), 2), "f1_std": round(float(np.std(f1s)), 2),
                                          "em_mean": round(float(np.mean(ems)), 2), "em_std": round(float(np.std(ems)), 2)}
        lines.append("| " + " | ".join(row) + " |")

    if include_extra_improved:
        row_big = ["*Qwen3.5-9B (best prompt, 1 call)*"]
        for t in TASKS:
            best_b = max(all_td[t]["big_scores"].values(), key=lambda x: x[0])
            row_big += [f"{best_b[0]:.2f}", f"{best_b[1]:.2f}"]
        lines.append("| " + " | ".join(row_big) + " |")

    row_ora = ["*Oracle (Upper Bound)*"]
    for t in TASKS:
        f1, em = all_heur[t]["Oracle"]
        row_ora += [f"*{f1:.2f}*", f"*{em:.2f}*"]
    lines.append("| " + " | ".join(row_ora) + " |")

    # --- 2. Cross-Dataset Transferability (Table 3 & 4 schema) ---
    lines += ["\n## 2. Chuyển giao liên tập dữ liệu (Tương ứng Table 3 & Table 4 — Drop %)\n"]
    pairs_a = ("hotpotqa->newsqa", "hotpotqa->vimqa")
    lines += [
        "### Train trên HotpotQA → Test trên NewsQA (EN) & ViMQA (VI)",
        "| Top-K | HotpotQA → NewsQA (F1 Drop%) | HotpotQA → NewsQA (EM Drop%) | HotpotQA → ViMQA (F1 Drop%) | HotpotQA → ViMQA (EM Drop%) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in K_TRANSFER:
        d1 = transfer_res[pairs_a[0]][k]
        d2 = transfer_res[pairs_a[1]][k]
        lines.append(f"| {k} | {d1[0]:.2f} | {d1[1]:.2f} | {d2[0]:.2f} | {d2[1]:.2f} |")

    pairs_b = ("newsqa->hotpotqa", "newsqa->viquad")
    lines += [
        "\n### Train trên NewsQA → Test trên HotpotQA (EN) & ViQuAD (VI)",
        "| Top-K | NewsQA → HotpotQA (F1 Drop%) | NewsQA → HotpotQA (EM Drop%) | NewsQA → ViQuAD (F1 Drop%) | NewsQA → ViQuAD (EM Drop%) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in K_TRANSFER:
        d1 = transfer_res[pairs_b[0]][k]
        d2 = transfer_res[pairs_b[1]][k]
        lines.append(f"| {k} | {d1[0]:.2f} | {d1[1]:.2f} | {d2[0]:.2f} | {d2[1]:.2f} |")

    # --- 3. Ablation: Top-K Clipping (Figure 3 schema) ---
    lines += [
        "\n## 3. Ablation: Top-K Clipping (Tương ứng Hình 3 — $\\Delta$ F1% & $\\Delta$ EM% so với K=24)\n",
        "| Top-K | HotpotQA ΔF1 | HotpotQA ΔEM | NewsQA ΔF1 | NewsQA ΔEM | ViMQA ΔF1 | ViMQA ΔEM | ViQuAD ΔF1 | ViQuAD ΔEM |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base24 = {t: (json_out["main"]["AgentRouter (K=24)"][t]["f1_mean"], json_out["main"]["AgentRouter (K=24)"][t]["em_mean"]) for t in TASKS}
    for k in K_SWEEP:
        row = [str(k)]
        for t in TASKS:
            f1s, ems = [], []
            for si in range(len(SEEDS)):
                f1, em = weighted_vote_eval(all_probs[t][si], all_td[t]["answers_24"], all_td[t]["agent_ids_24"], all_td[t]["golds"], k=k)
                f1s.append(f1); ems.append(em)
            df1 = 100.0 * (float(np.mean(f1s)) - base24[t][0]) / max(base24[t][0], 1e-6)
            dem = 100.0 * (float(np.mean(ems)) - base24[t][1]) / max(base24[t][1], 1e-6)
            row += [f"{df1:+.2f}%", f"{dem:+.2f}%"]
        lines.append("| " + " | ".join(row) + " |")

    # --- 4. Ablation: Layers & Hidden Dimensions (Figure 4 schema) ---
    lines += [
        "\n## 4. Ablation: Số tầng GNN & Chiều ẩn (Tương ứng Hình 4 — HotpotQA & ViMQA, K=24 F1)\n",
        "| Cấu hình | HotpotQA F1 | ViMQA F1 |",
        "| :--- | :---: | :---: |",
    ]
    for cfg_name in hp_ablation:
        h_f1 = hp_ablation[cfg_name]["hotpotqa"]
        v_f1 = hp_ablation[cfg_name]["vimqa"]
        lines.append(f"| `{cfg_name}` | {h_f1[0]:.2f} ± {h_f1[1]:.2f} | {v_f1[0]:.2f} ± {v_f1[1]:.2f} |")

    # --- 5. Per-Agent F1 & EM (Table 5 & 6 schema) ---
    lines += [
        "\n## 5. Điểm từng Agent riêng lẻ (Tương ứng Table 5 — F1 & Table 6 — EM)\n",
        "### Per-Agent F1 (%)",
        "| Benchmark | Backbone | Raw | CoT | SC | ReAct-Reflect | MAD | Summary |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in TASKS:
        pa = all_heur[t]["per_agent"]
        for bi, bb in enumerate(BACKBONE_ORDER):
            row = [f"**{t}**" if bi == 0 else "", bb]
            for st in STRAT_ORDER:
                row.append(f"{pa[f'BACKBONE::{bb}::AGENT::{st}']['f1']:.2f}")
            lines.append("| " + " | ".join(row) + " |")

    lines += [
        "\n### Per-Agent EM (%)",
        "| Benchmark | Backbone | Raw | CoT | SC | ReAct-Reflect | MAD | Summary |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in TASKS:
        pa = all_heur[t]["per_agent"]
        for bi, bb in enumerate(BACKBONE_ORDER):
            row = [f"**{t}**" if bi == 0 else "", bb]
            for st in STRAT_ORDER:
                row.append(f"{pa[f'BACKBONE::{bb}::AGENT::{st}']['em']:.2f}")
            lines.append("| " + " | ".join(row) + " |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_out


def main() -> None:
    global BACKBONE_ORDER, ACTIVE_BACKBONES, ACTIVE_ANS_ROOT, ACTIVE_BATCH
    ap = argparse.ArgumentParser(description="Run full 1-to-1 Paper vs Improved RouterGNN benchmark.")
    ap.add_argument("--profile", choices=("small", "paper_models"), default="small")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    ACTIVE_BATCH = max(1, int(args.batch))
    if args.profile == "paper_models":
        BACKBONE_ORDER = PAPER_BACKBONE_ORDER
        ACTIVE_BACKBONES = list(PAPER_BACKBONES)
        ACTIVE_ANS_ROOT = REPO / "data" / "llm_answers" / "paper_models" / "validation"
        out_dir = REPO / "results" / "paper_models"
        model_label = "4 LLM Paper (`Qwen2.5-7B`, `Llama-3-8B`, `Mixtral-8x7B`, `gpt-oss-20b`)"
    else:
        out_dir = REPO / "results"
        model_label = "4 LLM nhỏ"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Profile] {args.profile} | batch={ACTIVE_BATCH} | out={out_dir}")
    print(f"[Device] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    all_td, all_heur = {}, {}
    banks_orig, banks_upg = {}, {}
    for t in TASKS:
        print(f"[Load] {t} ...")
        td = load_task_data(t)
        all_td[t] = td
        all_heur[t] = compute_heuristics(td["answers_24"], td["agent_ids_24"], td["golds"], td["folds"])
        b_orig, b_upg = build_banks_for_task(td, device)
        banks_orig[t] = b_orig
        banks_upg[t] = b_upg
        print(f"  -> {t}: N={len(td['golds'])}, orig_edges={len(b_orig.edge_types)}, upg_edges={len(b_upg.edge_types)}")

    results_summary = {}
    for mode_key, spec_name, banks, out_file, title, subtitle, extra_flag in [
        (
            "original",
            "original",
            banks_orig,
            out_dir / "02_original_code_results.md",
            f"02 — Original Code Benchmark Results (`paper_original` RouterGNN trên {model_label})",
            "**Cấu hình:** Code gốc `SPECS['original']` (`kg_links.parquet` 24 call LLM dựng KG, `id_only` embedding, `use_instance_norm=True`, `fix_edge_order=False`, `lr=1e-4`, `epochs=10`, `tau=0.25`, 3 seeds `42, 43, 44` × 5-fold CV trên 4 bộ `validation`: HotpotQA 700, NewsQA 510, ViMQA 698, ViQuAD 700).",
            False,
        ),
        (
            "improved",
            "upgraded",
            banks_upg,
            out_dir / "03_improved_results.md",
            f"03 — Improved Code Benchmark Results (`improved` Zero-LLM KG + Upgraded RouterGNN trên {model_label})",
            "**Cấu hình:** Code nâng cấp `SPECS['upgraded']` (`kg_mode='zero_llm'` 0 call dựng KG, cạnh `REL` 2 chiều, `rich` embedding + 12-dim `struct_feat`, `fix_edge_order=True`, `factorized=True`, `online_type=True`, `learnable_temp=True`, `use_residual=True`, `lr=3e-4`, `epochs=20`, `tau=0.20`, 3 seeds `42, 43, 44` × 5-fold CV trên cùng 4 bộ `validation`).",
            True,
        ),
    ]:
        print(f"\n================ RUNNING {mode_key.upper()} ================")
        probs_map, grp_map = {}, {}
        for t in TASKS:
            ts = time.time()
            p, g = run_cv_router(spec_name, banks[t], all_td[t], device, hid_dim=256, num_layers=2)
            probs_map[t] = p
            grp_map[t] = g
            f1_24 = [weighted_vote_eval(p[si], all_td[t]["answers_24"], all_td[t]["agent_ids_24"], all_td[t]["golds"], k=24)[0] for si in range(len(SEEDS))]
            print(f"  [{mode_key}] {t:10s} K=24 F1 = {np.mean(f1_24):.2f} ± {np.std(f1_24):.2f} ({time.time()-ts:.1f}s)")

        # Cross-dataset transferability
        print(f"  [{mode_key}] Cross-dataset transferability ...")
        transfer_res = {
            "hotpotqa->newsqa": eval_cross_transfer(grp_map["hotpotqa"], banks["newsqa"], all_td["newsqa"], probs_map["newsqa"]),
            "hotpotqa->vimqa": eval_cross_transfer(grp_map["hotpotqa"], banks["vimqa"], all_td["vimqa"], probs_map["vimqa"]),
            "newsqa->hotpotqa": eval_cross_transfer(grp_map["newsqa"], banks["hotpotqa"], all_td["hotpotqa"], probs_map["hotpotqa"]),
            "newsqa->viquad": eval_cross_transfer(grp_map["newsqa"], banks["viquad"], all_td["viquad"], probs_map["viquad"]),
        }

        # Hyperparameter ablation (Figure 4): Layers {1, 2, 3} & Hidden Dim {64, 128, 256} (5-fold CV)
        print(f"  [{mode_key}] Hyperparameter ablation (Layers & Hidden Dim) ...")
        hp_ablation: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for cfg_label, n_lay, h_dim in [
            ("layers=1, hid=256", 1, 256),
            ("layers=2, hid=256 (default)", 2, 256),
            ("layers=3, hid=256", 3, 256),
            ("layers=2, hid=64", 2, 64),
            ("layers=2, hid=128", 2, 128),
        ]:
            hp_ablation[cfg_label] = {}
            for t in ("hotpotqa", "vimqa"):
                if n_lay == 2 and h_dim == 256:
                    p_ab = probs_map[t]
                else:
                    p_ab, _ = run_cv_router(spec_name, banks[t], all_td[t], device, hid_dim=h_dim, num_layers=n_lay, seeds=(42,))
                # Compute fold-level F1 std if single seed, or seed-level std if 3 seeds
                if p_ab.shape[0] > 1:
                    f1s = [weighted_vote_eval(p_ab[si], all_td[t]["answers_24"], all_td[t]["agent_ids_24"], all_td[t]["golds"], k=24)[0] for si in range(p_ab.shape[0])]
                else:
                    folds_t = all_td[t]["folds"]
                    f1s = []
                    for fk in range(5):
                        idx_f = [i for i in range(len(folds_t)) if folds_t[i] == fk]
                        sub_ans = {a: [all_td[t]["answers_24"][a][i] for i in idx_f] for a in all_td[t]["agent_ids_24"]}
                        sub_g = [all_td[t]["golds"][i] for i in idx_f]
                        f1s.append(weighted_vote_eval(p_ab[0, idx_f], sub_ans, all_td[t]["agent_ids_24"], sub_g, k=24)[0])
                hp_ablation[cfg_label][t] = (round(float(np.mean(f1s)), 2), round(float(np.std(f1s)), 2))

        results_summary[mode_key] = write_report(
            out_file, title, subtitle, all_heur, probs_map, all_td, transfer_res, hp_ablation, include_extra_improved=extra_flag
        )
        print(f"  [Saved] {out_file}")

    (out_dir / "benchmark_summary.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] All benchmarks finished in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
