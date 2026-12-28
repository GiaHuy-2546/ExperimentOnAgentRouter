# -*- coding: utf-8 -*-
"""
Kaggle CPU #2 — Axis 2: E3 (H1a PPR Isolation & H1b 2-hop Bridge-Path) + E4 (H2a Mixed-EN/VI Routing & H2b Partner Routing).

Usage:
  python upgrades/large4/run_e3_e4.py --out <out_dir> [--limit 0] [--seeds 3]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "upgrades") not in sys.path:
    sys.path.insert(0, str(REPO / "upgrades"))
if str(REPO / "improved") not in sys.path:
    sys.path.insert(0, str(REPO / "improved"))

from large4.common import (  # noqa: E402
    TASKS,
    TASK_BUDGET,
    VLLM3_BACKBONES,
    agent_id,
    boot_ci,
    fmt_ci,
    load_task_bundle,
    pct,
    score_arrays,
    summarize_scores,
    write_json,
)
from large4.scorers import build_candidate_dataset, cross_validate_scorer, eval_chosen_seeds  # noqa: E402
from agentrouter_train.evidence import _base_title, multiword_names, pack, split_paragraphs  # noqa: E402
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score, normalize_space  # noqa: E402

T0 = time.time()
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ==============================================================================
# E3 (H1a): Clean 4-way Isolation of Paragraph-Entity Graph in `evidence.py`
# ==============================================================================
def rank_paragraphs_ablation(question: str, titles: Sequence[str], paras: Sequence[str]) -> Dict[str, Tuple[List[int], np.ndarray]]:
    """
    Isolates `tfidf_only` vs `tfidf_in_question` (0 edges) vs `ppr_no_inq` (edges, no title bonus) vs `full_ppr`.
    Returns `{mode: (ranking_order, scores)}`.
    """
    n = len(paras)
    if n <= 1:
        ones = np.ones(n, dtype=np.float64)
        return {m: (list(range(n)), ones) for m in ("tfidf_only", "tfidf_in_question", "ppr_no_inq", "full_ppr")}

    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(paras) + [question])
    sim = (vec.transform([question]) @ vec.transform(paras).T).toarray()[0].astype(np.float64)
    sim_norm = sim / (sim.max() + 1e-9)

    low = [p.lower() for p in paras]
    names = [set(multiword_names(p)) for p in paras]
    bases = [_base_title(t) for t in titles]
    q_low = question.lower()
    in_question = np.array([1.0 if len(b) > 3 and b.lower() in q_low else 0.0 for b in bases], dtype=np.float64)

    # Paragraph-Entity adjacency (exact logic of evidence.py)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j and len(bases[j]) > 3 and bases[j].lower() in low[i]:
                adj[i, j] += 1.0
                adj[j, i] += 1.0
            if i < j:
                shared = 0.3 * min(len(names[i] & names[j]), 3)
                adj[i, j] += shared
                adj[j, i] += shared
    trans = adj / np.maximum(adj.sum(1, keepdims=True), 1e-9)

    def _ppr(seed_raw: np.ndarray) -> np.ndarray:
        s0 = seed_raw / (seed_raw.sum() + 1e-9)
        sc = s0.copy()
        for _ in range(20):
            sc = 0.5 * s0 + 0.5 * (trans.T @ sc)
        return sc

    sc_tfidf = sim_norm
    sc_inq = sim_norm + in_question
    sc_ppr_no_inq = _ppr(sim_norm)
    sc_ppr_full = _ppr(sim_norm + in_question)

    return {
        "tfidf_only": (np.argsort(-sc_tfidf).tolist(), sc_tfidf),
        "tfidf_in_question": (np.argsort(-sc_inq).tolist(), sc_inq),
        "ppr_no_inq": (np.argsort(-sc_ppr_no_inq).tolist(), sc_ppr_no_inq),
        "full_ppr": (np.argsort(-sc_ppr_full).tolist(), sc_ppr_full),
    }


def run_h1a(bundle: Dict[str, Any]) -> Dict[str, Any]:
    task = bundle["task"]
    budget = TASK_BUDGET.get(task, 4000)
    log(f"[{task}] E3 H1a: isolating TF-IDF vs in_question vs PPR (budget={budget}) ...")
    modes = ("tfidf_only", "tfidf_in_question", "ppr_no_inq", "full_ppr")
    # Also try tighter budget (2000 chars) where paragraph selection really matters!
    out_by_budget: Dict[str, Any] = {}
    for b_val in (2000, budget):
        kept_gold: Dict[str, np.ndarray] = {m: np.zeros(bundle["n"], dtype=np.float64) for m in modes}
        kept_20b_ans: Dict[str, np.ndarray] = {m: np.zeros(bundle["n"], dtype=np.float64) for m in modes}
        n_multi = 0
        aid_20b = agent_id("gpt_oss_20b", "raw")
        for i, q in enumerate(bundle["questions"]):
            ctx = q["context"]
            titles, paras = split_paragraphs(ctx)
            if len(paras) > 1:
                n_multi += 1
            ranks = rank_paragraphs_ablation(q["question"], titles, paras)
            g_c = canon_for_match(q["gold"])
            a_c = canon_for_match(bundle["matrix"][aid_20b][i])
            for m in modes:
                view = pack(ranks[m][0], paras, b_val)
                v_c = canon_for_match(view)
                # For yes/no, check if question entities survive instead of "đúng"/"không"
                if q["is_yesno"] and g_c in ("yes", "no", "đúng", "không"):
                    q_ents = [canon_for_match(nm) for nm in multiword_names(q["question"])]
                    kept_gold[m][i] = float(all(e in v_c for e in q_ents)) if q_ents else 1.0
                else:
                    kept_gold[m][i] = float(bool(g_c) and (g_c in v_c))
                kept_20b_ans[m][i] = float(bool(a_c) and (a_c in v_c))

        groups = bundle["groups"]
        b_res: Dict[str, Any] = {"n_multi_para": n_multi, "modes": {}}
        for m in modes:
            b_res["modes"][m] = {
                "gold_span_kept_pct": pct(kept_gold[m]),
                "ans_20b_kept_pct": pct(kept_20b_ans[m]),
            }
        b_res["deltas_95ci"] = {
            "inq_minus_tfidf": boot_ci(kept_gold["tfidf_in_question"] - kept_gold["tfidf_only"], groups),
            "full_ppr_minus_inq": boot_ci(kept_gold["full_ppr"] - kept_gold["tfidf_in_question"], groups),
            "full_ppr_minus_tfidf": boot_ci(kept_gold["full_ppr"] - kept_gold["tfidf_only"], groups),
            "ppr_no_inq_minus_tfidf": boot_ci(kept_gold["ppr_no_inq"] - kept_gold["tfidf_only"], groups),
        }
        out_by_budget[f"budget_{b_val}"] = b_res
    return out_by_budget


# ==============================================================================
# E3 (H1b): 2-hop Bridge-Path Features inside Answer Scorer
# ==============================================================================
def _build_para_entity_graph(context: str, question: str) -> Dict[str, Any]:
    titles, paras = split_paragraphs(context)
    # If single paragraph (NewsQA / ViQuAD), split into sentences so graph features remain well-defined
    if len(paras) <= 1:
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(normalize_space(context)) if s.strip()]
        titles = [""] * len(sents)
        paras = sents
    n = len(paras)
    if n == 0:
        return {"n": 0}

    paras_c = [canon_for_match(p) for p in paras]
    low = [p.lower() for p in paras]
    names = [set(multiword_names(p)) for p in paras]
    bases = [_base_title(t) for t in titles]
    q_low = question.lower()
    q_names = {canon_for_match(nm) for nm in multiword_names(question) if len(nm) >= 2}
    q_title_hits = {i for i, b in enumerate(bases) if len(b) > 3 and b.lower() in q_low}
    q_ent_paras = set(q_title_hits)
    for i, pc in enumerate(paras_c):
        if any(qn and qn in pc for qn in q_names):
            q_ent_paras.add(i)

    # Adjacency & PPR
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j and len(bases[j]) > 3 and bases[j].lower() in low[i]:
                adj[i, j] += 1.0
                adj[j, i] += 1.0
            if i < j:
                shared = 0.3 * min(len(names[i] & names[j]), 3)
                adj[i, j] += shared
                adj[j, i] += shared

    # Fallback adjacency for sentence graphs without capitalized overlaps: link adjacent sentences weakly
    for i in range(n - 1):
        if adj[i].sum() == 0 and n > 1:
            adj[i, i + 1] += 0.1
            adj[i + 1, i] += 0.1

    deg = adj.sum(1)
    ranks = rank_paragraphs_ablation(question, titles, paras)
    ppr = ranks["full_ppr"][1]

    # Shortest hop distance from any question-entity paragraph
    hop = np.full(n, 99, dtype=np.int32)
    dq: deque[int] = deque()
    for s in q_ent_paras:
        hop[s] = 0
        dq.append(s)
    while dq:
        u = dq.popleft()
        if hop[u] >= 4:
            continue
        for v in range(n):
            if adj[u, v] > 0.25 and hop[v] > hop[u] + 1:
                hop[v] = hop[u] + 1
                dq.append(v)

    # 2-hop bridge path count matrix A^2 (strong edges > 0.25)
    bin_adj = (adj > 0.25).astype(np.float64)
    np.fill_diagonal(bin_adj, 0.0)
    two_hop = bin_adj @ bin_adj

    return {
        "n": n,
        "paras_c": paras_c,
        "ppr": ppr,
        "hop": hop,
        "deg": deg,
        "q_ent_paras": q_ent_paras,
        "q_names": q_names,
        "two_hop": two_hop,
    }


def _make_bridge_extractor():
    cache: Dict[str, Dict[str, Any]] = {}

    def extract(q: dict, cands: List[str]) -> np.ndarray:
        qid = q["qid"]
        if qid not in cache:
            cache[qid] = _build_para_entity_graph(q["context"], q["question"])
        g = cache[qid]
        if g["n"] == 0:
            return np.zeros((len(cands), 8), dtype=np.float64)

        paras_c = g["paras_c"]
        ppr = g["ppr"]
        hop = g["hop"]
        deg = g["deg"]
        q_paras = g["q_ent_paras"]
        two_hop = g["two_hop"]
        n = g["n"]
        ppr_max = float(ppr.max()) + 1e-9

        cand_ppr_scores = []
        raw_feats = []
        for c in cands:
            kc = canon_for_match(c)
            hit_p = [i for i, pc in enumerate(paras_c) if kc and kc in pc]
            if not hit_p:
                cand_ppr_scores.append(0.0)
                raw_feats.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                continue
            best_ppr = max(float(ppr[i]) for i in hit_p) / ppr_max
            min_hop = min(int(hop[i]) for i in hit_p)
            is_2hop = float(min_hop == 2)
            # Bridge path count from q_ent_paras -> hit_p
            b_cnt = 0.0
            if q_paras:
                b_cnt = sum(float(two_hop[qp, hp]) for qp in q_paras for hp in hit_p if qp != hp)
            q_overlap = float(len(set(hit_p) & q_paras)) / max(len(q_paras), 1) if q_paras else 0.0
            cent = max(float(deg[i]) for i in hit_p) / max(float(deg.max()), 1.0)
            cand_ppr_scores.append(best_ppr)
            raw_feats.append([
                best_ppr,
                min(min_hop, 5) / 5.0,
                is_2hop,
                float(min_hop == 0),
                math.log1p(b_cnt),
                q_overlap,
                cent,
            ])

        # Add PPR margin vs runner-up competing candidate
        arr_ppr = np.array(cand_ppr_scores, dtype=np.float64)
        rows = []
        for idx, rf in enumerate(raw_feats):
            others = np.delete(arr_ppr, idx) if len(arr_ppr) > 1 else np.zeros(1)
            margin = float(arr_ppr[idx] - others.max())
            rows.append(rf + [margin])
        return np.asarray(rows, dtype=np.float64)

    return extract


def run_h1b(bundle: Dict[str, Any], seeds: int = 3) -> Dict[str, Any]:
    task = bundle["task"]
    log(f"[{task}] E3 H1b: Scorer vs Scorer + 2-hop Bridge-Path ...")
    # Use 3 vLLM models x all 6 prompts (18 agents)
    agents = [agent_id(m, p) for m in VLLM3_BACKBONES for p in bundle["prompts"]]
    n = bundle["n"]
    golds = bundle["golds"]
    groups = bundle["groups"]
    folds = bundle["folds"]
    is_yn = bundle["is_yesno"]
    answers_list = [[bundle["matrix"][a][i] for a in agents] for i in range(n)]

    # Disagreement / ambiguity slice: top-2 distinct models (`gpt_oss_20b:raw` vs `qwen2p5_7b:raw`) disagree
    a20 = bundle["matrix"][agent_id("gpt_oss_20b", "raw")]
    a7 = bundle["matrix"][agent_id("qwen2p5_7b", "raw")]
    disagree = np.array([f1_score(a20[i], a7[i]) < 0.8 for i in range(n)], dtype=bool)

    bridge_fn = _make_bridge_extractor()
    d_base_mse = build_candidate_dataset(bundle["questions"], answers_list, agents, extra_fn=None, use_rich_interactions=False)
    d_br_mse = build_candidate_dataset(bundle["questions"], answers_list, agents, extra_fn=bridge_fn, use_rich_interactions=False)
    d_base_lw = build_candidate_dataset(bundle["questions"], answers_list, agents, extra_fn=None, use_rich_interactions=True)
    d_br_lw = build_candidate_dataset(bundle["questions"], answers_list, agents, extra_fn=bridge_fn, use_rich_interactions=True)

    f1_bm, em_bm = eval_chosen_seeds(cross_validate_scorer(d_base_mse, folds, "mse", seeds)[0], golds)
    f1_brm, em_brm = eval_chosen_seeds(cross_validate_scorer(d_br_mse, folds, "mse", seeds)[0], golds)
    f1_bl, em_bl = eval_chosen_seeds(cross_validate_scorer(d_base_lw, folds, "listwise", seeds)[0], golds)
    f1_brl, em_brl = eval_chosen_seeds(cross_validate_scorer(d_br_lw, folds, "listwise", seeds)[0], golds)

    def _slice_cmp(fa: np.ndarray, fb: np.ndarray, ea: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        gm = [g for g, keep in zip(groups, mask) if keep]
        return {
            "n": int(mask.sum()),
            "base_f1": pct(fa[mask]),
            "bridge_f1": pct(fb[mask]),
            "bridge_em": pct(ea[mask]),
            "diff_ci": boot_ci((fb - fa)[mask], gm),
        }

    return {
        "disagree_count": int(disagree.sum()),
        "disagree_share_pct": round(100.0 * float(disagree.mean()), 2),
        "mse": {
            "all": summarize_scores(f1_brm, em_brm, is_yn, task, ref_f1=f1_bm, groups=groups),
            "base_all_f1": pct(f1_bm),
            "disagree_slice": _slice_cmp(f1_bm, f1_brm, em_brm, disagree),
            "non_yesno_disagree": _slice_cmp(f1_bm, f1_brm, em_brm, disagree & (~is_yn)) if task == "vimqa" else None,
        },
        "listwise": {
            "all": summarize_scores(f1_brl, em_brl, is_yn, task, ref_f1=f1_bl, groups=groups),
            "base_all_f1": pct(f1_bl),
            "disagree_slice": _slice_cmp(f1_bl, f1_brl, em_brl, disagree),
            "non_yesno_disagree": _slice_cmp(f1_bl, f1_brl, em_brl, disagree & (~is_yn)) if task == "vimqa" else None,
        },
    }


# ==============================================================================
# E4 (H2a & H2b): Mixed-EN / Mixed-VI Routing (Shortcut `n_paras` Eliminated!)
# ==============================================================================
def _normalized_sentence_entity_graph_features(question: str, context: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns `(scale_invariant_topology_feats, diagnostic_format_only_feats)`.
    Uniform sentence segmentation across ALL 4 datasets (NO `Title:` split!)
    and STRICTLY forbids `n_paras`, `n_sents`, `context_chars`, `context_words` in topology features.
    """
    # Strip `Title:` markers uniformly so format tags never leak dataset identity!
    clean_ctx = re.sub(r"\bTitle:\s*", "", str(context or ""))
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(normalize_space(clean_ctx)) if s.strip()]
    titles_raw, paras_raw = split_paragraphs(context)
    diag_format = np.array([
        float(len(paras_raw)),
        float(len(str(context or ""))),
        float("Title:" in str(context or "")),
    ], dtype=np.float64)

    n = len(sents)
    if n == 0:
        return np.zeros(10, dtype=np.float64), diag_format

    # Cap/normalize entity extraction uniformly across sentences
    sent_ents: List[set] = []
    ent_freq: Counter[str] = Counter()
    for s in sents:
        es = {canon_for_match(nm) for nm in multiword_names(s) if len(nm) >= 2}
        sent_ents.append(es)
        for e in es:
            ent_freq[e] += 1

    q_ents = {canon_for_match(nm) for nm in multiword_names(question) if len(nm) >= 2}
    q_sent_sets = [i for i, es in enumerate(sent_ents) if es & q_ents]
    n_q_ents = len(q_ents)
    frac_q_ents_linked = (
        sum(1 for qe in q_ents if any(qe in es for es in sent_ents)) / max(n_q_ents, 1)
        if n_q_ents > 0
        else 0.0
    )

    # Normalized question-entity dispersion across sentence positions (in [0, 1])
    if len(q_sent_sets) >= 2 and n > 1:
        span_ratio = (max(q_sent_sets) - min(q_sent_sets)) / float(n - 1)
        q_sent_frac = len(q_sent_sets) / float(n)
    else:
        span_ratio = 0.0
        q_sent_frac = len(q_sent_sets) / float(max(n, 1))

    # Build Sentence-Entity co-occurrence graph (edges = shared entity across sentences)
    ent_to_sents: Dict[str, List[int]] = defaultdict(list)
    for i, es in enumerate(sent_ents):
        for e in es:
            ent_to_sents[e].append(i)

    adj = np.zeros((n, n), dtype=np.float64)
    for e, slist in ent_to_sents.items():
        if len(slist) > 1 and len(slist) <= 20:
            for a_i in range(len(slist)):
                for b_i in range(a_i + 1, len(slist)):
                    u, v = slist[a_i], slist[b_i]
                    adj[u, v] += 1.0
                    adj[v, u] += 1.0

    edge_bin = (adj > 0).astype(np.float64)
    np.fill_diagonal(edge_bin, 0.0)
    possible_edges = max(n * (n - 1) / 2.0, 1.0)
    edge_density = float(edge_bin.sum() / 2.0) / possible_edges

    # 2-hop bridge density (fraction of sentence pairs reachable in exactly 2 hops, not 1)
    a2 = edge_bin @ edge_bin
    np.fill_diagonal(a2, 0.0)
    two_hop_only = ((a2 > 0) & (edge_bin == 0)).astype(np.float64)
    bridge_2hop_density = float(two_hop_only.sum() / 2.0) / possible_edges

    # Scale-invariant PPR concentration (entropy normalized by log(n), top1-top2 gap)
    deg = adj.sum(1)
    trans = adj / np.maximum(deg[:, None], 1e-9)
    seed = np.array([1.0 if i in q_sent_sets else 0.05 for i in range(n)], dtype=np.float64)
    seed /= seed.sum() + 1e-9
    ppr = seed.copy()
    for _ in range(15):
        ppr = 0.5 * seed + 0.5 * (trans.T @ ppr)
    ppr = np.maximum(ppr, 0.0)
    ppr /= ppr.sum() + 1e-9
    ppr_sorted = np.sort(ppr)[::-1]
    ppr_gap = float(ppr_sorted[0] - (ppr_sorted[1] if n > 1 else 0.0))
    ppr_entropy_norm = float(-np.sum(ppr * np.log(np.maximum(ppr, 1e-12)))) / max(math.log(max(n, 2)), 1e-9)

    # Repeated-entity ratio & avg normalized degree
    n_unique_e = len(ent_freq)
    repeated_ent_ratio = sum(1 for v in ent_freq.values() if v >= 2) / max(n_unique_e, 1)
    avg_deg_ratio = float(edge_bin.sum(1).mean()) / max(n - 1, 1)
    # Whether >= 2 distinct question entities sit in disjoint sentences (classic multi-hop indicator, scale-invariant!)
    disjoint_q_ent_ratio = 0.0
    if len(q_ents) >= 2:
        q_pos = {qe: set(ent_to_sents.get(qe, [])) for qe in q_ents}
        non_empty = [s for s in q_pos.values() if s]
        if len(non_empty) >= 2:
            pairs = 0
            disj = 0
            for i in range(len(non_empty)):
                for j in range(i + 1, len(non_empty)):
                    pairs += 1
                    if not (non_empty[i] & non_empty[j]):
                        disj += 1
            disjoint_q_ent_ratio = disj / max(pairs, 1)

    topo = np.array([
        frac_q_ents_linked,
        span_ratio,
        q_sent_frac,
        edge_density,
        bridge_2hop_density,
        ppr_gap,
        ppr_entropy_norm,
        repeated_ent_ratio,
        avg_deg_ratio,
        disjoint_q_ent_ratio,
    ], dtype=np.float64)
    return np.nan_to_num(topo, nan=0.0, posinf=0.0, neginf=0.0), diag_format


def _build_mixed_stream(b1: Dict[str, Any], b2: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Combine two same-language datasets into a single domain-blind stream with disjoint folds."""
    qs = []
    golds = []
    groups = []
    folds = []
    domains = []
    is_yn = []
    agents = [agent_id(m, "raw") for m in VLLM3_BACKBONES]
    mat: Dict[str, List[str]] = {a: [] for a in agents}
    for b in (b1, b2):
        for i, q in enumerate(b["questions"]):
            qs.append(q)
            golds.append(b["golds"][i])
            groups.append(f"{b['task']}::{b['groups'][i]}")
            folds.append(int(b["folds"][i]))
            domains.append(b["task"])
            is_yn.append(bool(b["is_yesno"][i]))
            for a in agents:
                mat[a].append(b["matrix"][a][i])
    return {
        "name": name,
        "domains": domains,
        "d_names": (b1["task"], b2["task"]),
        "n": len(qs),
        "questions": qs,
        "golds": golds,
        "groups": groups,
        "folds": np.array(folds, dtype=int),
        "is_yesno": np.array(is_yn, dtype=bool),
        "agents": agents,
        "matrix": mat,
    }


def _eval_h2a_stream(stream: Dict[str, Any], seeds: int = 2) -> Dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    name = stream["name"]
    log(f"[{name}] E4 H2a: First-Agent Routing (shortcut-free Sentence-Entity Graph) ...")
    n = stream["n"]
    agents = stream["agents"]  # [qwen2p5_7b:raw, llama3_8b:raw, gpt_oss_20b:raw]
    golds = stream["golds"]
    groups = stream["groups"]
    folds = stream["folds"]
    domains = np.array(stream["domains"])
    d1, d2 = stream["d_names"]

    f1m = np.array([[f1_score(stream["matrix"][a][i], golds[i]) for a in agents] for i in range(n)], dtype=np.float64)
    emm = np.array([[float(exact_match(stream["matrix"][a][i], golds[i])) for a in agents] for i in range(n)], dtype=np.float64)
    y_diff = f1m[:, agents.index(agent_id("gpt_oss_20b", "raw"))] - f1m[:, agents.index(agent_id("qwen2p5_7b", "raw"))]

    topo_list, fmt_list = [], []
    for q in stream["questions"]:
        tf, df = _normalized_sentence_entity_graph_features(q["question"], q["context"])
        topo_list.append(tf)
        fmt_list.append(df)
    X_topo = np.vstack(topo_list)
    X_fmt = np.vstack(fmt_list)
    q_texts = [q["question"] for q in stream["questions"]]

    unique_f = sorted(set(folds.tolist()))
    idx_20b = agents.index(agent_id("gpt_oss_20b", "raw"))
    idx_7b = agents.index(agent_id("qwen2p5_7b", "raw"))

    def _run_regressor(kind: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        oof_f1, oof_em = np.zeros(n), np.zeros(n)
        picks = np.zeros(n, dtype=int)
        for fk in unique_f:
            tr, te = np.where(folds != fk)[0], np.where(folds == fk)[0]
            if len(tr) == 0 or len(te) == 0:
                continue
            if kind == "format_only":
                m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_fmt[tr], f1m[tr])
                pred = m.predict(X_fmt[te])
            elif kind == "graph_topo":
                m = make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(X_topo[tr], f1m[tr])
                pred = m.predict(X_topo[te])
            elif kind == "text_only":
                vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1200, min_df=2, sublinear_tf=True)
                Xtr_t = vec.fit_transform([q_texts[i] for i in tr])
                Xte_t = vec.transform([q_texts[i] for i in te])
                m = Ridge(alpha=8.0).fit(Xtr_t, f1m[tr])
                pred = m.predict(Xte_t)
            elif kind == "text_plus_graph":
                vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1200, min_df=2, sublinear_tf=True)
                sc = StandardScaler().fit(X_topo[tr])
                Xtr_c = np.hstack([vec.fit_transform([q_texts[i] for i in tr]).toarray(), sc.transform(X_topo[tr]) * 0.5])
                Xte_c = np.hstack([vec.transform([q_texts[i] for i in te]).toarray(), sc.transform(X_topo[te]) * 0.5])
                m = Ridge(alpha=15.0).fit(Xtr_c, f1m[tr])
                pred = m.predict(Xte_c)
            else:
                raise ValueError(kind)
            # Pick best predicted backbone (restrict to 20B vs 7B or all 3)
            pk = np.argmax(pred, axis=1)
            for j, qi in enumerate(te):
                picks[qi] = int(pk[j])
                oof_f1[qi] = f1m[qi, pk[j]]
                oof_em[qi] = emm[qi, pk[j]]
        return oof_f1, oof_em, picks

    res_methods: Dict[str, Any] = {}
    f1_20b, em_20b = f1m[:, idx_20b], emm[:, idx_20b]
    f1_7b, em_7b = f1m[:, idx_7b], emm[:, idx_7b]
    best_static = f1_20b if float(f1_20b.mean()) >= float(f1_7b.mean()) else f1_7b
    best_static_name = "static_20b" if float(f1_20b.mean()) >= float(f1_7b.mean()) else "static_7b"

    raw_f1s: Dict[str, np.ndarray] = {"static_20b": f1_20b, "static_7b": f1_7b}
    for key, f1_a, em_a, pk in [
        ("static_20b", f1_20b, em_20b, np.full(n, idx_20b)),
        ("static_7b", f1_7b, em_7b, np.full(n, idx_7b)),
        ("diagnostic_format_only", *_run_regressor("format_only")),
        ("text_only", *_run_regressor("text_only")),
        ("graph_topology_norm", *_run_regressor("graph_topo")),
        ("text_plus_graph", *_run_regressor("text_plus_graph")),
    ]:
        raw_f1s[key] = f1_a
        m1, m2 = domains == d1, domains == d2
        res_methods[key] = {
            "f1": pct(f1_a),
            "em": pct(em_a),
            "vs_best_static_ci": boot_ci(f1_a - best_static, groups),
            f"{d1}_f1": pct(f1_a[m1]),
            f"{d2}_f1": pct(f1_a[m2]),
            "pick_20b_pct": round(100.0 * float((pk == idx_20b).mean()), 1),
            "pick_7b_pct": round(100.0 * float((pk == idx_7b).mean()), 1),
        }

    # Check domain-leakage diagnostic (how well format_only separates domains vs topo!)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y_dom = (domains == d1).astype(int)
    p_fmt, p_topo = np.zeros(n), np.zeros(n)
    for fk in unique_f:
        tr, te = np.where(folds != fk)[0], np.where(folds == fk)[0]
        if len(tr) == 0 or len(te) == 0 or len(set(y_dom[tr])) < 2:
            continue
        p_fmt[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(X_fmt[tr], y_dom[tr]).predict_proba(X_fmt[te])[:, 1]
        p_topo[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(X_topo[tr], y_dom[tr]).predict_proba(X_topo[te])[:, 1]
    auc_fmt = round(float(roc_auc_score(y_dom, p_fmt)), 3) if len(set(y_dom)) == 2 else 0.5
    auc_topo = round(float(roc_auc_score(y_dom, p_topo)), 3) if len(set(y_dom)) == 2 else 0.5

    oracle_f1 = pct(f1m.max(axis=1))
    return {
        "n": n,
        "domains": [d1, d2],
        "best_static": best_static_name,
        "oracle_backbone_f1": oracle_f1,
        "domain_id_auc_format_only": auc_fmt,
        "domain_id_auc_graph_topo": auc_topo,
        "methods": res_methods,
        "graph_vs_text_ci": boot_ci(raw_f1s["graph_topology_norm"] - raw_f1s["text_only"], groups),
        "combo_vs_text_ci": boot_ci(raw_f1s["text_plus_graph"] - raw_f1s["text_only"], groups),
        "combo_vs_best_static_ci": boot_ci(raw_f1s["text_plus_graph"] - best_static, groups),
        "mean_20b_minus_7b_d1": round(100.0 * float(y_diff[domains == d1].mean()), 2),
        "mean_20b_minus_7b_d2": round(100.0 * float(y_diff[domains == d2].mean()), 2),
    }


def _eval_h2b_partner_routing(stream: Dict[str, Any], price: float = 0.01) -> Dict[str, Any]:
    """
    H2b: State-conditioned Partner Routing at step 2.
    After calling `gpt_oss_20b:raw`, choose action in `{STOP, ASK llama3_8b, ASK qwen2p5_7b}`.
    Compared against `Fixed Cascade` (`ASK qwen2p5_7b` always, and `ASK llama3_8b` always) via Nested CV.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = stream["n"]
    golds = stream["golds"]
    groups = stream["groups"]
    folds = stream["folds"]
    a20 = stream["matrix"][agent_id("gpt_oss_20b", "raw")]
    a7 = stream["matrix"][agent_id("qwen2p5_7b", "raw")]
    a8 = stream["matrix"][agent_id("llama3_8b", "raw")]

    f_stop = np.array([f1_score(a20[i], golds[i]) for i in range(n)], dtype=np.float64)
    # 2-answer utility: optimistic/oracle partner check vs simple merge rule (len/context match)
    f_ask7 = np.array([max(f1_score(a20[i], golds[i]), f1_score(a7[i], golds[i])) if f1_score(a20[i], a7[i]) < 0.8 else f1_score(a20[i], golds[i]) for i in range(n)])
    f_ask8 = np.array([max(f1_score(a20[i], golds[i]), f1_score(a8[i], golds[i])) if f1_score(a20[i], a8[i]) < 0.8 else f1_score(a20[i], golds[i]) for i in range(n)])

    # Realistic evaluation WITHOUT oracle: pick partner answer when it appears in context more tightly or shorter non-empty
    def _pick2(x1: str, x2: str, ctx: str) -> str:
        c1, c2 = canon_for_match(x1), canon_for_match(x2)
        if not c1:
            return x2
        if not c2:
            return x1
        ctx_c = canon_for_match(ctx)
        in1, in2 = (c1 in ctx_c), (c2 in ctx_c)
        if in2 and not in1:
            return x2
        return x1

    r_ask7 = np.array([f1_score(_pick2(a20[i], a7[i], stream["questions"][i]["context"]), golds[i]) for i in range(n)])
    r_ask8 = np.array([f1_score(_pick2(a20[i], a8[i], stream["questions"][i]["context"]), golds[i]) for i in range(n)])

    # Features available right after step 1 (NO gold, NO n_paras shortcut!)
    X = []
    for i, q in enumerate(stream["questions"]):
        c20 = canon_for_match(a20[i])
        ctx_c = canon_for_match(q["context"])
        in_ctx = float(bool(c20) and c20 in ctx_c)
        is_empty = float(not c20)
        is_bool = float(c20 in ("yes", "no", "đúng", "không", "có", "sai"))
        ans_len = float(len(c20.split()))
        tf, _ = _normalized_sentence_entity_graph_features(q["question"], q["context"])
        X.append([in_ctx, is_empty, is_bool, ans_len, *tf.tolist()])
    X_arr = np.asarray(X, dtype=np.float64)

    util = np.column_stack([f_stop, r_ask8 - price, r_ask7 - price])
    labels = np.argmax(util, axis=1)
    oof_f1 = np.zeros(n)
    oof_calls = np.zeros(n)
    action_counts = np.zeros(3, dtype=int)
    for fk in sorted(set(folds.tolist())):
        tr, te = np.where(folds != fk)[0], np.where(folds == fk)[0]
        if len(tr) == 0 or len(te) == 0 or len(set(labels[tr])) < 2:
            oof_f1[te] = r_ask7[te]
            oof_calls[te] = 2.0
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000)).fit(X_arr[tr], labels[tr])
        preds = clf.predict(X_arr[te])
        for j, qi in enumerate(te):
            ac = int(preds[j])
            action_counts[ac] += 1
            if ac == 0:
                oof_f1[qi] = f_stop[qi]
                oof_calls[qi] = 1.0
            elif ac == 1:
                oof_f1[qi] = r_ask8[qi]
                oof_calls[qi] = 2.0
            else:
                oof_f1[qi] = r_ask7[qi]
                oof_calls[qi] = 2.0

    # Oracle partner choice (upper bound diagnostic)
    return {
        "price": price,
        "fixed_stop_20b_f1": pct(f_stop),
        "fixed_ask_qwen7b_f1": pct(r_ask7),
        "fixed_ask_llama8b_f1": pct(r_ask8),
        "partner_router_f1": pct(oof_f1),
        "partner_router_calls": round(float(oof_calls.mean()), 3),
        "router_minus_fixed_qwen_ci": boot_ci(oof_f1 - r_ask7, groups),
        "router_minus_fixed_llama_ci": boot_ci(oof_f1 - r_ask8, groups),
        "action_dist_stop_llama_qwen": [int(x) for x in action_counts],
        "oracle_gain_ask7_over_stop": round(100.0 * float((f_ask7 - f_stop).mean()), 2),
        "oracle_gain_ask8_over_stop": round(100.0 * float((f_ask8 - f_stop).mean()), 2),
    }


def _render_report(results: Dict[str, Any]) -> str:
    L = ["# Large-4 Axis 2 Report — E3 (H1 PPR & Bridge-Path) + E4 (H2 Mixed-EN/VI Routing)", ""]
    L += ["## E3 — H1a: Upstream Paragraph-Entity Graph Isolation", ""]
    for task in ("hotpotqa", "vimqa", "newsqa", "viquad"):
        if task not in results["e3_h1a"]:
            continue
        L += [f"### {task.upper()}", ""]
        for bk, bv in results["e3_h1a"][task].items():
            m = bv["modes"]
            d = bv["deltas_95ci"]
            L.append(
                f"- **{bk}** (multi-para={bv['n_multi_para']}): `tfidf` {m['tfidf_only']['gold_span_kept_pct']}% | "
                f"`tfidf+inq` {m['tfidf_in_question']['gold_span_kept_pct']}% | "
                f"`ppr_no_inq` {m['ppr_no_inq']['gold_span_kept_pct']}% | "
                f"`full_ppr` {m['full_ppr']['gold_span_kept_pct']}% | "
                f"`full_ppr - inq`: {fmt_ci(d['full_ppr_minus_inq'])}"
            )
        L += [""]

    L += ["## E3 — H1b: 2-hop Bridge-Path in Answer Scorer", "", "| Dataset | Scorer | Base All | +Bridge All | Δ All (95% CI) | Disagree n | Base Dis. | +Bridge Dis. | Δ Dis. (95% CI) |", "| :-- | :-- | --: | --: | :-- | --: | --: | --: | :-- |"]
    for task, tv in results["e3_h1b"].items():
        for sm in ("mse", "listwise"):
            s = tv[sm]
            ds = s["disagree_slice"]
            L.append(
                f"| {task} | {sm} | {s['base_all_f1']} | {s['all']['f1']} | {fmt_ci(s['all']['diff_ci'])} | "
                f"{ds.get('n', 0)} | {ds.get('base_f1', '-')} | {ds.get('bridge_f1', '-')} | "
                f"{fmt_ci(ds['diff_ci']) if 'diff_ci' in ds else '-'} |"
            )
    L += [""]

    L += ["## E4 — H2a: Mixed-EN / Mixed-VI First-Agent Routing (No `n_paras` Shortcut)", ""]
    for sname, sv in results["e4_h2a"].items():
        d1, d2 = sv["domains"]
        L += [
            f"### {sname} (n={sv['n']}, best static=`{sv['best_static']}`, oracle=`{sv['oracle_backbone_f1']}`)",
            f"- Shortcut audit (Domain-ID AUC): `format_only` = **{sv['domain_id_auc_format_only']}**, `graph_topology_norm` = **{sv['domain_id_auc_graph_topo']}**",
            f"- `20B - 7B`: {d1} `{sv['mean_20b_minus_7b_d1']:+.2f}`, {d2} `{sv['mean_20b_minus_7b_d2']:+.2f}`",
            "",
            "| Method | F1 | EM | vs Best Static (95% CI) | " + d1 + " | " + d2 + " | 20B% | 7B% |",
            "| :-- | --: | --: | :-- | --: | --: | --: | --: |",
        ]
        for mk, mv in sv["methods"].items():
            L.append(
                f"| {mk} | {mv['f1']} | {mv['em']} | {fmt_ci(mv['vs_best_static_ci'])} | "
                f"{mv[f'{d1}_f1']} | {mv[f'{d2}_f1']} | {mv['pick_20b_pct']}% | {mv['pick_7b_pct']}% |"
            )
        L += [f"- `graph_topo - text_only`: {fmt_ci(sv['graph_vs_text_ci'])}; `text+graph - best_static`: {fmt_ci(sv['combo_vs_best_static_ci'])}", ""]

    L += ["## E4 — H2b: Partner Routing (Step 2)", "", "| Stream | Stop 20B | Fixed Qwen7B | Fixed Llama8B | Partner Router | Calls | Router-Qwen (95% CI) |", "| :-- | --: | --: | --: | --: | --: | :-- |"]
    for sname, sv in results["e4_h2b"].items():
        L.append(
            f"| {sname} | {sv['fixed_stop_20b_f1']} | {sv['fixed_ask_qwen7b_f1']} | {sv['fixed_ask_llama8b_f1']} | "
            f"{sv['partner_router_f1']} | {sv['partner_router_calls']} | {fmt_ci(sv['router_minus_fixed_qwen_ci'])} |"
        )
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    bundles: Dict[str, Dict[str, Any]] = {}
    for task in tasks:
        bundles[task] = load_task_bundle(task, repo_root=repo_root, split="validation", limit=args.limit, include_qwen9b=False)

    results: Dict[str, Any] = {"meta": {"limit": args.limit, "seeds": args.seeds, "tasks": tasks}, "e3_h1a": {}, "e3_h1b": {}, "e4_h2a": {}, "e4_h2b": {}}
    for task in tasks:
        results["e3_h1a"][task] = run_h1a(bundles[task])
        results["e3_h1b"][task] = run_h1b(bundles[task], seeds=args.seeds)

    if "hotpotqa" in bundles and "newsqa" in bundles:
        s_en = _build_mixed_stream(bundles["hotpotqa"], bundles["newsqa"], "Mixed-EN")
        results["e4_h2a"]["Mixed-EN"] = _eval_h2a_stream(s_en, seeds=args.seeds)
        results["e4_h2b"]["Mixed-EN"] = _eval_h2b_partner_routing(s_en)
    if "vimqa" in bundles and "viquad" in bundles:
        s_vi = _build_mixed_stream(bundles["vimqa"], bundles["viquad"], "Mixed-VI")
        results["e4_h2a"]["Mixed-VI"] = _eval_h2a_stream(s_vi, seeds=args.seeds)
        results["e4_h2b"]["Mixed-VI"] = _eval_h2b_partner_routing(s_vi)

    for task in tasks:
        single_s = {
            "name": task,
            "domains": [task] * bundles[task]["n"],
            "d_names": (task, task),
            "n": bundles[task]["n"],
            "questions": bundles[task]["questions"],
            "golds": bundles[task]["golds"],
            "groups": bundles[task]["groups"],
            "folds": bundles[task]["folds"],
            "is_yesno": bundles[task]["is_yesno"],
            "agents": [agent_id(m, "raw") for m in VLLM3_BACKBONES],
            "matrix": {agent_id(m, "raw"): bundles[task]["matrix"][agent_id(m, "raw")] for m in VLLM3_BACKBONES},
        }
        results["e4_h2b"][task] = _eval_h2b_partner_routing(single_s)

    write_json(results, out_dir / "e3_e4_results.json")
    (out_dir / "e3_e4_report.md").write_text(_render_report(results), encoding="utf-8")
    log("DONE E3+E4")


if __name__ == "__main__":
    main()
