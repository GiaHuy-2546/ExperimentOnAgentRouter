# -*- coding: utf-8 -*-
"""
Kaggle CPU — H3 (E5) Subtractive Ablation on Validation:
Isolate TRUE KG-Graph Topology vs Question-Cue Regexes inside `KG-Abstract (11)`.

In `upgrades/continual/kg_abstract/motifs.py`, `extract_motifs_and_types()` combines:
  1. Pure KG entity-graph topology (`hop2_ents` -> `MOTIF::2-hop-bridge` vs `MOTIF::1-hop-lookup`,
     `entity_num >= 135` -> `MOTIF::high-distractor-subgraph`, and graph-extracted `DATE`/`NUM`
     entity types on `qhits` + 1-hop neighborhood)
  2. Regex question cues (`who/where/org/work/comparison/numeric` -> `TYPE::PERSON/LOC/ORG/WORK/DATE/NUM`,
     `MOTIF::entity-comparison`, `MOTIF::numeric-aggregation`).

This script runs a strictly matched 5-seed subtractive ablation comparing:
  - `static_fallback`: static offline ranking with fallback
  - `global_beta_0kg`: discounted Beta bandit on `ROOT::GLOBAL` only (0 KG, 0 cues)
  - `kg_graph_only`: ONLY graph-topology nodes (0 question regexes!)
  - `question_cue_only`: ONLY question-regex nodes (0 graph topology!)
  - `kg_abstract_full`: Full `KG-Abstract (11)` (exact E5 method)

Reports F1, Calls, ViMQA Non-Yes/No, and paired cluster bootstrap 95% CIs for:
  - `graph_only - global`
  - `cue_only - global`
  - `full - cue_only` (incremental value of KG topology on top of question cues)
  - `graph_only - cue_only`
  - `full - global`

Usage:
  python upgrades/large4/run_e5_ablation.py --out <out_dir> [--limit 0] [--seeds 5]
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "upgrades"), str(REPO / "upgrades" / "continual"), str(REPO / "improved")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ContinualLearning.baselines import StaticRouterBaseline  # noqa: E402
from ContinualLearning.data_loader import load_paper_models_dataset  # noqa: E402
from ContinualLearning.onboarding import select_stratified_probes  # noqa: E402
from ContinualLearning.reward import compute_label_free_rewards, f1_score  # noqa: E402
from kg_abstract import ContinualKGMemory  # noqa: E402
from kg_abstract.memory import GLOBAL_NODE  # noqa: E402
from kg_abstract.motifs import (  # noqa: E402
    _NER_TO_TYPE_NODE,
    _RE_COMPARISON,
    _RE_NUMERIC,
    _RE_ORG,
    _RE_WHERE,
    _RE_WHO,
    _RE_WORK,
    _compute_topology,
)
from large4.common import VLLM3_BACKBONES, boot_ci, fmt_ci, pct, write_json  # noqa: E402

T0 = time.time()
GRAPH_ONLY_NODES = [
    "MOTIF::1-hop-lookup",
    "MOTIF::2-hop-bridge",
    "MOTIF::high-distractor-subgraph",
    "TYPE::DATE",
    "TYPE::NUM",
    "GRAPH::qhit_multi",
    "GRAPH::deg_high",
]
CUE_ONLY_NODES = [
    "TYPE::PERSON",
    "TYPE::ORG",
    "TYPE::LOC",
    "TYPE::DATE",
    "TYPE::NUM",
    "TYPE::WORK",
    "MOTIF::entity-comparison",
    "MOTIF::numeric-aggregation",
]


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def _agent_id(llm: str, prompt: str = "raw") -> str:
    return f"BACKBONE::{llm}::AGENT::{prompt}"


def _extract_graph_only_nodes(item: Dict[str, Any], distractor_threshold: int = 135) -> Dict[str, float]:
    """
    Pure entity-graph topology nodes (ZERO question regexes!).
    Uses exact stats computed from the entity co-occurrence graph in `data_loader.py` + `motifs.py`.
    """
    stats = item["motifs"]["stats"]
    hop2_num = int(stats.get("hop2_num", 0))
    ent_num = int(stats.get("entity_num", 0))
    qhit_num = int(stats.get("qhit_num", 0))
    max_deg = int(stats.get("max_degree", 0))

    raw_w: Dict[str, float] = {}
    if hop2_num >= 1:
        raw_w["MOTIF::2-hop-bridge"] = 1.5
    else:
        raw_w["MOTIF::1-hop-lookup"] = 1.5
    if ent_num >= distractor_threshold:
        raw_w["MOTIF::high-distractor-subgraph"] = 1.0
    if qhit_num >= 2:
        raw_w["GRAPH::qhit_multi"] = 1.0
    if max_deg >= 6:
        raw_w["GRAPH::deg_high"] = 0.8

    # Also check graph-extracted DATE/NUM entities present in question text (lexical match, no question-type regex)
    q_low = str(item.get("question", "")).lower()
    date_hits = 0
    num_hits = 0
    for nm in item.get("entity_names", []):
        s = str(nm)
        if s.lower() in q_low:
            if len(s) == 4 and s.isdigit() and 1000 <= int(s) <= 2100:
                date_hits += 1
            elif any(ch.isdigit() for ch in s):
                num_hits += 1
    if date_hits > 0:
        raw_w["TYPE::DATE"] = 1.0
    if num_hits > 0:
        raw_w["TYPE::NUM"] = 1.0

    tot = sum(raw_w.values()) or 1.0
    return {k: v / tot for k, v in raw_w.items()}


def _extract_cue_only_nodes(question: str) -> Dict[str, float]:
    """
    Pure question-regex nodes (ZERO entity graph / topology!).
    Mirrors the exact regex portion of `kg_abstract/motifs.py`.
    """
    q = str(question or "")
    raw_w: Dict[str, float] = {}
    if _RE_WHO.search(q):
        raw_w["TYPE::PERSON"] = 1.5
    if _RE_WHERE.search(q):
        raw_w["TYPE::LOC"] = 1.5
    if _RE_ORG.search(q):
        raw_w["TYPE::ORG"] = 1.2
    if _RE_WORK.search(q):
        raw_w["TYPE::WORK"] = 1.2
    if _RE_NUMERIC.search(q):
        if re.search(r"\b(year|when|born|died|started|founded|date)\b", q, re.IGNORECASE):
            raw_w["TYPE::DATE"] = 1.5
        else:
            raw_w["TYPE::NUM"] = 1.5
        raw_w["MOTIF::numeric-aggregation"] = 1.4
    if _RE_COMPARISON.search(q):
        raw_w["MOTIF::entity-comparison"] = 1.8

    if not raw_w:
        raw_w["TYPE::PERSON"] = 0.5
    tot = sum(raw_w.values()) or 1.0
    return {k: v / tot for k, v in raw_w.items()}


def _attach_ablation_views(items: List[Dict[str, Any]]) -> None:
    for it in items:
        it["nodes_full"] = dict(it["motifs"]["active_nodes"])
        it["nodes_graph_only"] = _extract_graph_only_nodes(it)
        it["nodes_cue_only"] = _extract_cue_only_nodes(it["question"])


def _corrupt_item(item: Dict[str, Any], bad_agent: str, donor_ans: str, mode: str) -> Dict[str, Any]:
    it = dict(item)
    ans = dict(item["answers"])
    f1m = dict(item["f1"])
    if mode == "hard_dropout":
        ans[bad_agent] = ""
        f1m[bad_agent] = 0.0
    elif mode == "silent_degrade":
        ans[bad_agent] = donor_ans
        f1m[bad_agent] = f1_score(donor_ans, item["gold"])
    it["answers"] = ans
    it["f1"] = f1m
    return it


def _run_ablation_stream(
    stream: List[Dict[str, Any]],
    warm_items: List[Dict[str, Any]],
    init_agents: List[str],
    regime: str,
    eps_audit: float,
    seed: int,
    inject_events: Optional[Dict[int, List[str]]] = None,
    probe_pool: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    rng_audit = random.Random(seed + 1000)
    methods = ("static_fallback", "global_beta_0kg", "kg_graph_only", "question_cue_only", "kg_abstract_full")

    static = StaticRouterBaseline(init_agents)
    static.fit_offline([it["f1"] for it in warm_items])

    mems: Dict[str, ContinualKGMemory] = {
        "global_beta_0kg": ContinualKGMemory(
            agent_ids=init_agents, abstract_nodes=[GLOBAL_NODE], decay=0.95, gamma=0.30, global_weight=1.0, strategy="ucb", seed=seed
        ),
        "kg_graph_only": ContinualKGMemory(
            agent_ids=init_agents, abstract_nodes=GRAPH_ONLY_NODES, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed
        ),
        "question_cue_only": ContinualKGMemory(
            agent_ids=init_agents, abstract_nodes=CUE_ONLY_NODES, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed
        ),
        "kg_abstract_full": ContinualKGMemory(
            agent_ids=init_agents, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed
        ),
    }

    node_key = {
        "global_beta_0kg": lambda it: {GLOBAL_NODE: 1.0},
        "kg_graph_only": lambda it: it["nodes_graph_only"],
        "question_cue_only": lambda it: it["nodes_cue_only"],
        "kg_abstract_full": lambda it: it["nodes_full"],
    }

    for mk, mem in mems.items():
        mem.warm_start_offline([(node_key[mk](it), it["f1"]) for it in warm_items], weight_scale=0.15)

    active_pool = list(init_agents)
    f1_by_m: Dict[str, List[float]] = {m: [] for m in methods}
    calls_by_m: Dict[str, List[float]] = {m: [] for m in methods}
    groups = [it["group"] for it in stream]
    vi_non_yn = np.array([(it["dataset"] == "vimqa" and not it.get("is_yesno", False)) for it in stream], dtype=bool)
    probes = select_stratified_probes(probe_pool, n_probes=20) if probe_pool else []

    for t, it in enumerate(stream):
        if inject_events and t in inject_events:
            for new_aid in inject_events[t]:
                if new_aid not in active_pool:
                    active_pool.append(new_aid)
                    for mk, mem in mems.items():
                        mem.register_agent(new_aid)
                        # Strictly identical micro-probe calibration across ALL bandit variants
                        # (no text-prior asymmetry, isolating pure node representation!)
                        for pi in probes:
                            if new_aid in pi["f1"]:
                                pr = pi["f1"][new_aid] if regime == "oracle" else compute_label_free_rewards(
                                    [new_aid], pi["answers"], pi["entity_names"], pi["reading"], is_yesno=pi.get("is_yesno", False)
                                ).get(new_aid, 0.0)
                                mem.update(new_aid, node_key[mk](pi), pr, apply_decay=False)

        do_audit = (rng_audit.random() < eps_audit) and (len(active_pool) >= 2)
        cands_now = [a for a in active_pool if a in it["answers"]]
        if not cands_now:
            continue

        def _exec(ranked_aids: List[str]) -> Tuple[float, float, Dict[str, float]]:
            chosen = ranked_aids[0]
            spent = 1.0
            ans_txt = it["answers"].get(chosen, "")
            if not str(ans_txt).strip() and len(ranked_aids) > 1:
                fb = ranked_aids[1]
                spent = 2.0
                f1_val = it["f1"].get(fb, 0.0)
                r_fb = f1_val if regime == "oracle" else compute_label_free_rewards(
                    [fb], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)
                ).get(fb, 0.0)
                return f1_val, spent, {chosen: 0.0, fb: r_fb}

            f1_val = it["f1"].get(chosen, 0.0)
            if do_audit and len(ranked_aids) > 1:
                aud_peer = ranked_aids[1]
                spent = 2.0
                if regime == "oracle":
                    r_map = {chosen: it["f1"].get(chosen, 0.0), aud_peer: it["f1"].get(aud_peer, 0.0)}
                else:
                    peer_set = ranked_aids[: min(3, len(ranked_aids))]
                    if len(peer_set) >= 3:
                        spent = 3.0
                    ans_sub = {a: it["answers"].get(a, "") for a in peer_set}
                    r_map = compute_label_free_rewards(
                        [chosen, aud_peer], ans_sub, it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)
                    )
                return f1_val, spent, r_map

            if regime == "oracle":
                return f1_val, spent, {chosen: f1_val}
            r_lf = compute_label_free_rewards(
                [chosen], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)
            ).get(chosen, 0.0)
            return f1_val, spent, {chosen: r_lf}

        # Static
        st_rank = [a for a, _ in static.select_top_k(len(static.agent_ids)) if a in cands_now] or list(cands_now)
        f1_st, c_st, _ = _exec(st_rank)
        f1_by_m["static_fallback"].append(f1_st)
        calls_by_m["static_fallback"].append(c_st)

        # 4 Bandit variants
        for mk, mem in mems.items():
            anodes = node_key[mk](it)
            rk = [a for a, _, _, _ in mem.select_top_k(anodes, k=len(cands_now), candidate_agents=cands_now, explore=True)]
            f1_v, c_v, r_v = _exec(rk)
            for aid_u, rv in r_v.items():
                mem.update(aid_u, anodes, rv, apply_decay=True)
            f1_by_m[mk].append(f1_v)
            calls_by_m[mk].append(c_v)

    out: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        arr = np.array(f1_by_m[m], dtype=np.float64)
        rec: Dict[str, Any] = {
            "f1_arr": arr,
            "groups": groups,
            "f1": pct(arr),
            "calls": round(float(np.mean(calls_by_m[m])), 3),
        }
        if vi_non_yn.any():
            rec["vimqa_non_yesno_f1"] = pct(arr[vi_non_yn])
        out[m] = rec
    return out


def _aggregate(runs: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    methods = list(runs[0].keys())
    summary: Dict[str, Any] = {}
    for m in methods:
        entry: Dict[str, Any] = {
            "f1_mean": round(float(np.mean([r[m]["f1"] for r in runs])), 2),
            "f1_std": round(float(np.std([r[m]["f1"] for r in runs])), 2),
            "calls_mean": round(float(np.mean([r[m]["calls"] for r in runs])), 3),
        }
        if "vimqa_non_yesno_f1" in runs[0][m]:
            entry["vimqa_non_yesno_f1_mean"] = round(float(np.mean([r[m]["vimqa_non_yesno_f1"] for r in runs])), 2)
        summary[m] = entry

    all_groups = []
    diffs: Dict[str, List[float]] = {
        "full_minus_global": [],
        "graph_only_minus_global": [],
        "cue_only_minus_global": [],
        "full_minus_cue_only": [],
        "graph_only_minus_cue_only": [],
        "full_minus_graph_only": [],
    }
    for si, r in enumerate(runs):
        all_groups.extend([f"s{si}::{g}" for g in r["kg_abstract_full"]["groups"]])
        diffs["full_minus_global"].extend((r["kg_abstract_full"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist())
        diffs["graph_only_minus_global"].extend((r["kg_graph_only"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist())
        diffs["cue_only_minus_global"].extend((r["question_cue_only"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist())
        diffs["full_minus_cue_only"].extend((r["kg_abstract_full"]["f1_arr"] - r["question_cue_only"]["f1_arr"]).tolist())
        diffs["graph_only_minus_cue_only"].extend((r["kg_graph_only"]["f1_arr"] - r["question_cue_only"]["f1_arr"]).tolist())
        diffs["full_minus_graph_only"].extend((r["kg_abstract_full"]["f1_arr"] - r["kg_graph_only"]["f1_arr"]).tolist())

    summary["comparisons_95ci"] = {k: boot_ci(v, all_groups) for k, v in diffs.items()}
    return summary


def _render_report(results: Dict[str, Any]) -> str:
    L = [
        "# H3 (E5) Subtractive Ablation — KG Graph-Topology-Only vs Question-Cue-Only (Validation)",
        "",
        "Isolates whether the continual routing gain of `KG-Abstract (11)` comes from **entity-graph topology** (`kg_graph_only`), **question regex cues** (`question_cue_only`), or their combination (`kg_abstract_full`), under strictly matched probe/audit budgets.",
        "",
    ]
    for sname, by_reg in results["scenarios"].items():
        L += [
            f"## {sname}",
            "",
            "| Regime | ε | Static | Global (0-KG) | Graph-Only | Cue-Only | Full KG-Abs | Graph - Global | Cue - Global | Full - Cue (KG Δ) |",
            "| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |",
        ]
        for rk, sv in by_reg.items():
            reg, eps_s = rk.split("__eps_")
            c = sv["comparisons_95ci"]
            L.append(
                f"| {reg} | {eps_s} | {sv['static_fallback']['f1_mean']} | {sv['global_beta_0kg']['f1_mean']} | "
                f"{sv['kg_graph_only']['f1_mean']} | {sv['question_cue_only']['f1_mean']} | {sv['kg_abstract_full']['f1_mean']} | "
                f"{fmt_ci(c['graph_only_minus_global'])} | {fmt_ci(c['cue_only_minus_global'])} | {fmt_ci(c['full_minus_cue_only'])} |"
            )
        L += [""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo)

    log("Loading paper_models/validation (+ Qwen3.5-9B) for H3 Graph-vs-Cue ablation ...")
    ds_map = {}
    for t in ("hotpotqa", "newsqa", "vimqa", "viquad"):
        items = load_paper_models_dataset(
            t, repo_root=repo_root, split="validation", prompts=("raw",),
            include_llms=list(VLLM3_BACKBONES), include_qwen9b=True, limit=args.limit,
        )
        _attach_ablation_views(items)
        ds_map[t] = items

    base_agents = [_agent_id(m) for m in VLLM3_BACKBONES]
    q9_aid = next((a for it in ds_map["hotpotqa"] for a in it["answers"] if "qwen3p5_9b" in a), None)

    warm_hp = [it for it in ds_map["hotpotqa"] if it["fold"] == 0] or ds_map["hotpotqa"][: max(1, len(ds_map["hotpotqa"]) // 5)]
    rem_hp = [it for it in ds_map["hotpotqa"] if it["fold"] != 0] or ds_map["hotpotqa"]
    rem_nq = list(ds_map["newsqa"])
    warm_vm = [it for it in ds_map["vimqa"] if it["fold"] == 0] or ds_map["vimqa"][: max(1, len(ds_map["vimqa"]) // 5)]
    rem_vm = [it for it in ds_map["vimqa"] if it["fold"] != 0] or ds_map["vimqa"]
    rem_vq = list(ds_map["viquad"])

    def _corrupt_tail(items: List[Dict[str, Any]], bad_aid: str, mode: str, seed: int) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        arr = list(items)
        rng.shuffle(arr)
        cut = len(arr) // 2
        out_arr = list(arr[:cut])
        for i in range(cut, len(arr)):
            donor = arr[(i + 7) % len(arr)]["answers"].get(bad_aid, "unknown")
            out_arr.append(_corrupt_item(arr[i], bad_aid, donor, mode))
        return out_arr

    def _c1_vi(s: int):
        rng = random.Random(s)
        a, b = list(rem_vm), list(rem_vq)
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": warm_vm, "init": base_agents, "inject": None, "probe": None}

    def _c1_en(s: int):
        rng = random.Random(s)
        a, b = list(rem_hp), list(rem_nq)
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": warm_hp, "init": base_agents, "inject": None, "probe": None}

    def _c2_inject(s: int):
        rng = random.Random(s)
        pool = list(rem_hp) + list(rem_vm)
        rng.shuffle(pool)
        t_inj = max(1, len(pool) // 3)
        inj = [a for a in [_agent_id("gpt_oss_20b"), q9_aid] if a]
        return {"stream": pool, "warm": warm_hp, "init": [_agent_id("qwen2p5_7b"), _agent_id("llama3_8b")], "inject": {t_inj: inj}, "probe": warm_vm}

    def _c3b_silent(s: int):
        arr = _corrupt_tail(rem_hp + rem_vm, _agent_id("gpt_oss_20b"), "silent_degrade", s)
        return {"stream": arr, "warm": warm_hp, "init": base_agents, "inject": None, "probe": None}

    scenarios = [
        ("C1_VI_DomainFlip_ViMQA_to_ViQuAD", _c1_vi),
        ("C2_ColdStart_Inject_20B_and_9B", _c2_inject),
        ("C3b_SilentDegradation", _c3b_silent),
        ("C1_EN_DomainFlip_Hotpot_to_NewsQA", _c1_en),
    ]

    results: Dict[str, Any] = {"meta": {"limit": args.limit, "seeds": args.seeds}, "scenarios": {}}
    for sname, builder in scenarios:
        log(f"Running {sname} ...")
        results["scenarios"][sname] = {}
        for regime, eps_vals in (("oracle", (0.0,)), ("label_free", (0.10, 0.15))):
            for eps in eps_vals:
                runs = []
                for si in range(args.seeds):
                    cfg = builder(42 + si)
                    runs.append(
                        _run_ablation_stream(
                            stream=cfg["stream"],
                            warm_items=cfg["warm"],
                            init_agents=cfg["init"],
                            regime=regime,
                            eps_audit=eps,
                            seed=42 + si,
                            inject_events=cfg["inject"],
                            probe_pool=cfg["probe"],
                        )
                    )
                results["scenarios"][sname][f"{regime}__eps_{eps:g}"] = _aggregate(runs)
        write_json(results, out_dir / "e5_ablation_results.json")

    (out_dir / "e5_ablation_report.md").write_text(_render_report(results), encoding="utf-8")
    log("DONE H3 Graph-vs-Cue Ablation")


if __name__ == "__main__":
    main()
