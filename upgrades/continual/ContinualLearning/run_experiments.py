# -*- coding: utf-8 -*-
"""
ContinualLearning — Phase 5: Multi-Seed Stress-Test & Ablation Benchmark Suite.

Runs 100% locally on the 700 cached HotpotQA graphs + 24-agent answers (0 LLM calls)
averaged over 5 random stream permutations (mean +/- std):
  - Benchmark 0: Normal Test (100q HotpotQA) — Top-1 & Top-3 Weighted Voting
  - Stress Test 1: Cold-Start Agent Injection (4 strongest agents hidden offline -> injected online)
  - Stress Test 2: Non-Stationary Agent Dropout (top-2 agents fail at t=100 mid-stream)
  - Ablation Study:
      * Decay factor lambda in {1.0, 0.98, 0.95, 0.90, 0.85}
      * Micro-Probe Calibration size in {0, 15, 30, 50}

Saves full results to:
  - ContinualLearning/results/summary.json
  - ContinualLearning/results/report.md
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ContinualLearning.baselines import FlatLinUCB, OnlineSGDRouter, StaticRouterBaseline  # noqa: E402
from ContinualLearning.onboarding import onboard_cold_start_agent, select_stratified_probes  # noqa: E402
from ContinualLearning.reward import canon_for_match, compute_label_free_rewards, exact_match, f1_score  # noqa: E402
from kg_abstract import ALL_ABSTRACT_NODES, ContinualKGMemory, extract_motifs_and_types  # noqa: E402

SEEDS = [42, 123, 2024, 7, 99]


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return m, math.sqrt(max(var, 0.0))


def load_cache(cache_path: Path) -> Dict[str, Dict[str, str]]:
    by_qid: Dict[str, Dict[str, str]] = defaultdict(dict)
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_qid[str(rec["qid_md5"])][str(rec["agent_id"])] = str(rec.get("answer", ""))
    return by_qid


def load_split(json_dir: Path, cache: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(str(json_dir / "*.json"))):
        fname = os.path.basename(p)
        parts = fname.split("_", 1)
        qid_md5 = parts[1].replace(".graph.json", "").replace(".json", "") if len(parts) > 1 else fname
        with open(p, "r", encoding="utf-8") as f:
            g = json.load(f)
        answers = cache.get(qid_md5, {})
        if not answers:
            continue
        gold = str(g.get("answer", "") or "")
        ent_names = [str(e["id"]) for e in (g.get("entities") or []) if e.get("type") != "REL"]
        items.append(
            {
                "qid_md5": qid_md5,
                "question": str(g.get("question", "") or ""),
                "context": str(g.get("context", "") or ""),
                "gold": gold,
                "entity_names": ent_names,
                "motifs": extract_motifs_and_types(g),
                "answers": answers,
                "f1": {aid: f1_score(ans, gold) for aid, ans in answers.items()},
                "em": {aid: exact_match(ans, gold) for aid, ans in answers.items()},
            }
        )
    return items


def weighted_vote(selected: List[Tuple[str, float]], answers: Dict[str, str]) -> str:
    buckets: Dict[str, float] = defaultdict(float)
    raw_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for aid, weight in selected:
        ans = answers.get(aid, "").strip()
        if not ans:
            continue
        key = canon_for_match(ans) or ans.lower()
        buckets[key] += max(weight, 1e-6)
        raw_counts[key][ans] += 1
    if not buckets:
        return ""
    best_key = max(buckets.items(), key=lambda x: x[1])[0]
    return raw_counts[best_key].most_common(1)[0][0]


def _eval_continual_kg_stream(
    memory: ContinualKGMemory,
    stream: List[Dict[str, Any]],
    reward_mode: str = "oracle",
    uncertainty_k2_thresh: float = 0.08,
    disabled_after: Tuple[int, set] | None = None,
) -> Dict[str, Any]:
    f1s: List[float] = []
    regrets: List[float] = []
    picked_agents: List[str] = []
    k2_calls = 0

    for t, it in enumerate(stream):
        active = it["motifs"]["active_nodes"]
        ranked = memory.score_agents(active, explore=True)
        top1_id, _, _, top1_sigma = ranked[0]

        dead_set = disabled_after[1] if (disabled_after and t >= disabled_after[0]) else set()
        best_live_f1 = max((v for a, v in it["f1"].items() if a not in dead_set), default=0.0)

        true_f1 = 0.0 if top1_id in dead_set else it["f1"].get(top1_id, 0.0)
        f1s.append(true_f1)
        regrets.append(max(0.0, best_live_f1 - true_f1))
        picked_agents.append(top1_id)

        if reward_mode == "oracle":
            memory.update(top1_id, active, true_f1, apply_decay=True)
        else:
            if top1_sigma >= uncertainty_k2_thresh and len(ranked) >= 2:
                k2_calls += 1
                sel = [ranked[0][0], ranked[1][0]]
            else:
                sel = [top1_id]
            live_answers = {a: ("" if a in dead_set else it["answers"].get(a, "")) for a in sel}
            lf_rewards = compute_label_free_rewards(
                selected_agents=sel,
                answers_by_agent=live_answers,
                entity_names=it["entity_names"],
                context=it["context"],
            )
            for a, r_hat in lf_rewards.items():
                memory.update(a, active, r_hat, apply_decay=True)

    return {
        "f1s": f1s,
        "regrets": regrets,
        "picked_agents": picked_agents,
        "cum_f1": sum(f1s) / max(len(f1s), 1),
        "last50_f1": sum(f1s[-50:]) / max(min(len(f1s), 50), 1),
        "cum_regret": sum(regrets),
        "k2_calls": k2_calls,
    }


def _recovery_time(picked: List[str], dead_set: set, dropout_at: int, streak: int = 5) -> int:
    consec = 0
    for offset, aid in enumerate(picked[dropout_at:]):
        if aid not in dead_set:
            consec += 1
            if consec >= streak:
                return offset - streak + 1
        else:
            consec = 0
    return len(picked) - dropout_at


def _aggregate_method_runs(per_seed: Dict[str, List[Dict[str, float]]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for method, runs in per_seed.items():
        keys = runs[0].keys()
        agg: Dict[str, Any] = {}
        for k in keys:
            m, s = _mean_std([float(r[k]) for r in runs])
            agg[k] = {"mean": round(m, 4), "std": round(s, 4)}
        out[method] = agg
    return out


def run_benchmark_0_normal_test(
    train_items: List[Dict[str, Any]],
    test_items: List[Dict[str, Any]],
    agent_ids: List[str],
) -> Dict[str, Any]:
    """Benchmark 0: Normal 100q HotpotQA test (Top-1 and Top-3 Weighted Voting) across 5 seeds."""
    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        rng = random.Random(seed)
        stream = list(test_items)
        rng.shuffle(stream)

        # 1. Static Baseline
        static = StaticRouterBaseline(agent_ids)
        static.fit_offline([it["f1"] for it in train_items])
        t1_f1, t3_f1, t3_em = [], [], []
        for it in stream:
            p1 = static.select_top_k(1)[0][0]
            p3 = static.select_top_k(3)
            t1_f1.append(it["f1"][p1])
            pred3 = weighted_vote(p3, it["answers"])
            t3_f1.append(f1_score(pred3, it["gold"]))
            t3_em.append(exact_match(pred3, it["gold"]))
        per_seed["Static Baseline (Frozen)"].append(
            {"top1_f1": sum(t1_f1) / len(t1_f1), "top3_f1": sum(t3_f1) / len(t3_f1), "top3_em": sum(t3_em) / len(t3_em)}
        )

        # 2. Track #3 Offline Static (No Online Updates)
        mem_off = ContinualKGMemory(agent_ids, decay=1.0, gamma=0.0, global_weight=0.35, seed=seed)
        mem_off.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in train_items], weight_scale=0.15)
        t1_f1, t3_f1, t3_em = [], [], []
        for it in stream:
            active = it["motifs"]["active_nodes"]
            p1 = mem_off.select_top_k(active, k=1, explore=False)[0][0]
            p3 = [(a, max(s, 0.01)) for a, s, _, _ in mem_off.select_top_k(active, k=3, explore=False)]
            t1_f1.append(it["f1"][p1])
            pred3 = weighted_vote(p3, it["answers"])
            t3_f1.append(f1_score(pred3, it["gold"]))
            t3_em.append(exact_match(pred3, it["gold"]))
        per_seed["kg_abstract Memory (Offline Static)"].append(
            {"top1_f1": sum(t1_f1) / len(t1_f1), "top3_f1": sum(t3_f1) / len(t3_f1), "top3_em": sum(t3_em) / len(t3_em)}
        )

        # 3. Track #3 Online UCB (Oracle)
        for label, rmode in [
            ("Track3 KG Memory Online (Oracle)", "oracle"),
            ("Track3 KG Memory Online (Label-Free)", "label_free"),
        ]:
            t1_f1, t3_f1, t3_em = [], [], []
            for k in (1, 3):
                mem = ContinualKGMemory(agent_ids, decay=0.95, gamma=0.30, global_weight=0.35, seed=seed)
                mem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in train_items], weight_scale=0.15)
                for it in stream:
                    active = it["motifs"]["active_nodes"]
                    picked = mem.select_top_k(active, k=k, explore=True)
                    if k == 1:
                        t1_f1.append(it["f1"][picked[0][0]])
                    else:
                        pred3 = weighted_vote([(a, max(s, 0.01)) for a, s, _, _ in picked], it["answers"])
                        t3_f1.append(f1_score(pred3, it["gold"]))
                        t3_em.append(exact_match(pred3, it["gold"]))
                    sel_ids = [a for a, _, _, _ in picked]
                    if rmode == "oracle":
                        for a in sel_ids:
                            mem.update(a, active, it["f1"][a], apply_decay=True)
                    else:
                        lfr = compute_label_free_rewards(sel_ids, it["answers"], it["entity_names"], it["context"])
                        for a, rh in lfr.items():
                            mem.update(a, active, rh, apply_decay=True)
            per_seed[label].append(
                {"top1_f1": sum(t1_f1) / len(t1_f1), "top3_f1": sum(t3_f1) / len(t3_f1), "top3_em": sum(t3_em) / len(t3_em)}
            )

    return _aggregate_method_runs(per_seed)


def run_stress_test_1_cold_start(
    train_items: List[Dict[str, Any]],
    stream_base: List[Dict[str, Any]],
    agent_ids: List[str],
) -> Dict[str, Any]:
    """Stress Test 1 (5 seeds): Hide 4 strongest train agents offline -> inject online."""
    avg_train = {a: sum(it["f1"][a] for it in train_items) / len(train_items) for a in agent_ids}
    ranked_all = [a for a, _ in sorted(avg_train.items(), key=lambda x: x[1], reverse=True)]
    cold_agents = ranked_all[:4]
    cold_set = set(cold_agents)
    offline_agents = [a for a in agent_ids if a not in cold_set]
    probes = select_stratified_probes(train_items, n_probes=30)

    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        rng = random.Random(seed)
        stream = list(stream_base)
        rng.shuffle(stream)

        # 1. Static
        static = StaticRouterBaseline(offline_agents)
        static.fit_offline([{a: it["f1"][a] for a in offline_agents} for it in train_items])
        f1s, regs = [], []
        for it in stream:
            aid = static.select_top_k(1)[0][0]
            r = it["f1"][aid]
            f1s.append(r)
            regs.append(max(0.0, max(it["f1"].values()) - r))
        per_seed["Static AgentRouter (Frozen)"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last50_f1": sum(f1s[-50:]) / 50, "cum_regret": sum(regs), "new_agent_picks": 0}
        )

        # 2. Online SGD
        sgd = OnlineSGDRouter(offline_agents, dim=24, lr_offline=0.15, lr_online=0.30)
        sgd.fit_offline([(it["question"], {a: it["f1"][a] for a in offline_agents}) for it in train_items], epochs=5)
        for ca in cold_agents:
            sgd.register_agent(ca)
        f1s, regs, new_c = [], [], 0
        for it in stream:
            aid = sgd.select_top_k(it["question"], 1)[0][0]
            new_c += int(aid in cold_set)
            r = it["f1"][aid]
            f1s.append(r)
            regs.append(max(0.0, max(it["f1"].values()) - r))
            sgd.update_online(it["question"], aid, r)
        per_seed["Online SGD Router"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last50_f1": sum(f1s[-50:]) / 50, "cum_regret": sum(regs), "new_agent_picks": new_c}
        )

        # 3. Flat LinUCB
        linucb = FlatLinUCB(offline_agents, dim=24, alpha_ucb=0.45, decay=0.96)
        linucb.warm_start_offline([(it["question"], {a: it["f1"][a] for a in offline_agents}) for it in train_items], weight_scale=0.10)
        for ca in cold_agents:
            linucb.register_agent(ca)
        f1s, regs, new_c = [], [], 0
        for it in stream:
            aid = linucb.select_top_k(it["question"], 1, explore=True)[0][0]
            new_c += int(aid in cold_set)
            r = it["f1"][aid]
            f1s.append(r)
            regs.append(max(0.0, max(it["f1"].values()) - r))
            linucb.update(it["question"], aid, r)
        per_seed["Flat LinUCB (Text-Only, No KG)"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last50_f1": sum(f1s[-50:]) / 50, "cum_regret": sum(regs), "new_agent_picks": new_c}
        )

        # 4. Track #3 Oracle + 30 Micro-Probes
        mem_o = ContinualKGMemory(offline_agents, decay=0.95, gamma=0.35, global_weight=0.35, seed=seed)
        mem_o.warm_start_offline([(it["motifs"]["active_nodes"], {a: it["f1"][a] for a in offline_agents}) for it in train_items], weight_scale=0.10)
        for ca in cold_agents:
            onboard_cold_start_agent(mem_o, ca, probe_items=probes, reward_fn=lambda item, aid: item["f1"][aid], use_text_prior=True, probe_weight=0.45)
        ro = _eval_continual_kg_stream(mem_o, stream, reward_mode="oracle")
        per_seed["Track3 KG Memory (Oracle + Micro-Probe)"].append(
            {"cum_f1": ro["cum_f1"], "last50_f1": ro["last50_f1"], "cum_regret": ro["cum_regret"], "new_agent_picks": sum(1 for a in ro["picked_agents"] if a in cold_set)}
        )

        # 5. Track #3 Label-Free + 30 Label-Free Micro-Probes
        mem_lf = ContinualKGMemory(offline_agents, decay=0.95, gamma=0.35, global_weight=0.35, seed=seed)
        mem_lf.warm_start_offline([(it["motifs"]["active_nodes"], {a: it["f1"][a] for a in offline_agents}) for it in train_items], weight_scale=0.10)
        for ca in cold_agents:
            onboard_cold_start_agent(
                mem_lf, ca, probe_items=probes,
                reward_fn=lambda item, aid: compute_label_free_rewards([aid], item["answers"], item["entity_names"], item["context"])[aid],
                use_text_prior=True, probe_weight=0.45,
            )
        rlf = _eval_continual_kg_stream(mem_lf, stream, reward_mode="label_free")
        per_seed["Track3 KG Memory (Label-Free, 0 Gold Labels)"].append(
            {"cum_f1": rlf["cum_f1"], "last50_f1": rlf["last50_f1"], "cum_regret": rlf["cum_regret"], "new_agent_picks": sum(1 for a in rlf["picked_agents"] if a in cold_set)}
        )

    return {"cold_agents": cold_agents, "seeds": SEEDS, "methods": _aggregate_method_runs(per_seed)}


def run_stress_test_2_dropout(
    train_items: List[Dict[str, Any]],
    stream_base: List[Dict[str, Any]],
    agent_ids: List[str],
    dropout_at: int = 100,
) -> Dict[str, Any]:
    """Stress Test 2 (5 seeds): Top-2 agents fail at t=100 mid-stream."""
    avg_train = {a: sum(it["f1"][a] for it in train_items) / len(train_items) for a in agent_ids}
    top2 = [a for a, _ in sorted(avg_train.items(), key=lambda x: x[1], reverse=True)[:2]]
    dead_set = set(top2)

    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        rng = random.Random(seed)
        stream = list(stream_base)
        rng.shuffle(stream)

        # 1. Static
        static = StaticRouterBaseline(agent_ids)
        static.fit_offline([it["f1"] for it in train_items])
        picks, f1s = [], []
        for t, it in enumerate(stream):
            aid = static.select_top_k(1)[0][0]
            picks.append(aid)
            f1s.append(0.0 if (t >= dropout_at and aid in dead_set) else it["f1"][aid])
        per_seed["Static AgentRouter (Frozen)"].append(
            {
                "pre_f1": sum(f1s[:dropout_at]) / dropout_at,
                "post_f1": sum(f1s[dropout_at:]) / (len(f1s) - dropout_at),
                "dead_picks_post": sum(1 for a in picks[dropout_at:] if a in dead_set),
                "recovery_queries": _recovery_time(picks, dead_set, dropout_at),
            }
        )

        # 2. Online SGD
        sgd = OnlineSGDRouter(agent_ids, dim=24, lr_offline=0.15, lr_online=0.35)
        sgd.fit_offline([(it["question"], it["f1"]) for it in train_items], epochs=5)
        picks, f1s = [], []
        for t, it in enumerate(stream):
            aid = sgd.select_top_k(it["question"], 1)[0][0]
            picks.append(aid)
            r = 0.0 if (t >= dropout_at and aid in dead_set) else it["f1"][aid]
            f1s.append(r)
            sgd.update_online(it["question"], aid, r)
        per_seed["Online SGD Router"].append(
            {
                "pre_f1": sum(f1s[:dropout_at]) / dropout_at,
                "post_f1": sum(f1s[dropout_at:]) / (len(f1s) - dropout_at),
                "dead_picks_post": sum(1 for a in picks[dropout_at:] if a in dead_set),
                "recovery_queries": _recovery_time(picks, dead_set, dropout_at),
            }
        )

        # 3. Flat LinUCB
        linucb = FlatLinUCB(agent_ids, dim=24, alpha_ucb=0.45, decay=0.92)
        linucb.warm_start_offline([(it["question"], it["f1"]) for it in train_items], weight_scale=0.10)
        picks, f1s = [], []
        for t, it in enumerate(stream):
            aid = linucb.select_top_k(it["question"], 1, explore=True)[0][0]
            picks.append(aid)
            r = 0.0 if (t >= dropout_at and aid in dead_set) else it["f1"][aid]
            f1s.append(r)
            linucb.update(it["question"], aid, r)
        per_seed["Flat LinUCB (Text-Only, No KG)"].append(
            {
                "pre_f1": sum(f1s[:dropout_at]) / dropout_at,
                "post_f1": sum(f1s[dropout_at:]) / (len(f1s) - dropout_at),
                "dead_picks_post": sum(1 for a in picks[dropout_at:] if a in dead_set),
                "recovery_queries": _recovery_time(picks, dead_set, dropout_at),
            }
        )

        # 4 & 5. Track #3 Oracle & Label-Free
        for label, rmode in [
            ("Track3 KG Memory (Oracle, lambda=0.90)", "oracle"),
            ("Track3 KG Memory (Label-Free, lambda=0.90)", "label_free"),
        ]:
            mem = ContinualKGMemory(agent_ids, decay=0.90, gamma=0.35, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in train_items], weight_scale=0.10)
            res = _eval_continual_kg_stream(mem, stream, reward_mode=rmode, disabled_after=(dropout_at, dead_set))
            per_seed[label].append(
                {
                    "pre_f1": sum(res["f1s"][:dropout_at]) / dropout_at,
                    "post_f1": sum(res["f1s"][dropout_at:]) / (len(res["f1s"]) - dropout_at),
                    "dead_picks_post": sum(1 for a in res["picked_agents"][dropout_at:] if a in dead_set),
                    "recovery_queries": _recovery_time(res["picked_agents"], dead_set, dropout_at),
                }
            )

    return {"disabled_agents": top2, "dropout_at": dropout_at, "seeds": SEEDS, "methods": _aggregate_method_runs(per_seed)}


def run_ablations(
    train_items: List[Dict[str, Any]],
    stream_base: List[Dict[str, Any]],
    agent_ids: List[str],
) -> Dict[str, Any]:
    avg_train = {a: sum(it["f1"][a] for it in train_items) / len(train_items) for a in agent_ids}
    ranked = [a for a, _ in sorted(avg_train.items(), key=lambda x: x[1], reverse=True)]
    top2_set = set(ranked[:2])
    cold4 = ranked[:4]
    offline20 = [a for a in agent_ids if a not in set(cold4)]

    decay_runs: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    probe_runs: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        rng = random.Random(seed)
        stream = list(stream_base)
        rng.shuffle(stream)

        for lam in (1.0, 0.98, 0.95, 0.90, 0.85):
            mem = ContinualKGMemory(agent_ids, decay=lam, gamma=0.35, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in train_items], weight_scale=0.10)
            res = _eval_continual_kg_stream(mem, stream, reward_mode="oracle", disabled_after=(100, top2_set))
            decay_runs[f"lambda={lam:.2f}"].append(
                {
                    "post_f1": sum(res["f1s"][100:]) / (len(res["f1s"]) - 100),
                    "dead_picks_post": sum(1 for a in res["picked_agents"][100:] if a in top2_set),
                    "recovery_queries": _recovery_time(res["picked_agents"], top2_set, 100),
                }
            )

        for n_probes in (0, 15, 30, 50):
            mem = ContinualKGMemory(offline20, decay=0.95, gamma=0.35, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], {a: it["f1"][a] for a in offline20}) for it in train_items], weight_scale=0.10)
            probes = select_stratified_probes(train_items, n_probes=n_probes) if n_probes > 0 else []
            for ca in cold4:
                onboard_cold_start_agent(
                    mem, ca, probe_items=probes,
                    reward_fn=(lambda item, aid: item["f1"][aid]) if n_probes > 0 else None,
                    use_text_prior=True, probe_weight=0.45,
                )
            res = _eval_continual_kg_stream(mem, stream, reward_mode="oracle")
            probe_runs[f"probes={n_probes}"].append(
                {
                    "cum_f1": res["cum_f1"],
                    "last50_f1": res["last50_f1"],
                    "new_agent_picks": sum(1 for a in res["picked_agents"] if a in set(cold4)),
                }
            )

    return {
        "decay_ablation": _aggregate_method_runs(decay_runs),
        "probe_ablation": _aggregate_method_runs(probe_runs),
    }


def _fmt_pct(d: Dict[str, float]) -> str:
    return f"{d['mean']*100:.2f} ± {d['std']*100:.2f}%"


def _fmt_num(d: Dict[str, float], dec: int = 1) -> str:
    return f"{d['mean']:.{dec}f} ± {d['std']:.{dec}f}"


def write_markdown_report(
    out_path: Path,
    b0: Dict[str, Any],
    st1: Dict[str, Any],
    st2: Dict[str, Any],
    abl: Dict[str, Any],
) -> None:
    lines = [
        "# Báo cáo Thực nghiệm Track #3 — Học Liên tục trên Bộ nhớ KG Trừu tượng\n",
        f"**Bộ dữ liệu:** HotpotQA (500 train / 100 val / 100 test, 24 tác tử = 4 backbone × 6 chiến lược)  ",
        f"**Số seed xáo trộn luồng câu hỏi:** {len(SEEDS)} seeds `{SEEDS}` (báo cáo `mean ± std`, 0 lần gọi lại LLM)\n",
        "---\n",
        "## 0. Đánh giá Tập Test Bình thường (100 câu HotpotQA, 5 seeds)\n",
        "| Phương pháp | Top-1 F1 | Top-3 Vote F1 | Top-3 Vote EM |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, m in b0.items():
        lines.append(f"| {name} | {_fmt_pct(m['top1_f1'])} | {_fmt_pct(m['top3_f1'])} | {_fmt_pct(m['top3_em'])} |")

    lines += [
        "\n## 1. Stress Test 1 — Tiêm 4 Tác tử Cold-Start (Ẩn lúc train → Tiêm lúc test, 200 câu × 5 seeds)\n",
        "| Phương pháp | Cum F1 | Last-50 F1 | Cum Regret ↓ | Số lần chọn tác tử mới (/200) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in st1["methods"].items():
        lines.append(
            f"| {name} | {_fmt_pct(m['cum_f1'])} | {_fmt_pct(m['last50_f1'])} | "
            f"{_fmt_num(m['cum_regret'], 2)} | {_fmt_num(m['new_agent_picks'], 1)} |"
        )

    lines += [
        "\n## 2. Stress Test 2 — Sự cố Agent Dropout (Tắt 2 tác tử mạnh nhất tại $t=100$, 200 câu × 5 seeds)\n",
        "| Phương pháp | Pre-Dropout F1 | **Post-Dropout F1** | Gọi nhầm agent chết (/100) ↓ | Thời gian phục hồi (câu) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in st2["methods"].items():
        lines.append(
            f"| {name} | {_fmt_pct(m['pre_f1'])} | **{_fmt_pct(m['post_f1'])}** | "
            f"{_fmt_num(m['dead_picks_post'], 1)} | {_fmt_num(m['recovery_queries'], 1)} |"
        )

    lines += [
        "\n## 3. Ablation Study (5 seeds)\n",
        "### 3.1 Ảnh hưởng hệ số suy giảm $\\lambda$ (Kịch bản Dropout)",
        "| Hệ số suy giảm | Post-Dropout F1 | Gọi nhầm agent chết (/100) ↓ | Thời gian phục hồi (câu) ↓ |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k, m in abl["decay_ablation"].items():
        lines.append(f"| `{k}` | {_fmt_pct(m['post_f1'])} | {_fmt_num(m['dead_picks_post'], 1)} | {_fmt_num(m['recovery_queries'], 1)} |")

    lines += [
        "\n### 3.2 Ảnh hưởng số câu thăm dò Micro-Probe (Kịch bản Cold-Start)",
        "| Số câu Probe | Cum F1 | Last-50 F1 | Số lần chọn tác tử mới (/200) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k, m in abl["probe_ablation"].items():
        lines.append(f"| `{k}` | {_fmt_pct(m['cum_f1'])} | {_fmt_pct(m['last50_f1'])} | {_fmt_num(m['new_agent_picks'], 1)} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cache_path = REPO_DIR / "runs" / "hotpotqa_3runs" / "seed_42" / "agent_answers_cache.jsonl"
    cache = load_cache(cache_path)

    train_items = load_split(REPO_DIR / "data" / "hotpotqa_train_json", cache)
    val_items = load_split(REPO_DIR / "data" / "hotpotqa_val_json", cache)
    test_items = load_split(REPO_DIR / "data" / "hotpotqa_test_json", cache)
    stream_200 = val_items + test_items
    agent_ids = sorted(train_items[0]["f1"].keys())

    b0 = run_benchmark_0_normal_test(train_items, test_items, agent_ids)
    st1 = run_stress_test_1_cold_start(train_items, stream_200, agent_ids)
    st2 = run_stress_test_2_dropout(train_items, stream_200, agent_ids, dropout_at=100)
    abl = run_ablations(train_items, stream_200, agent_ids)

    out_dir = ROOT_DIR / "ContinualLearning" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "seeds": SEEDS,
                "benchmark_0_normal_test": b0,
                "stress_test_1_cold_start": st1,
                "stress_test_2_dropout": st2,
                "ablations": abl,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_markdown_report(out_dir / "report.md", b0, st1, st2, abl)

    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"[Saved] {out_dir / 'summary.json'} & {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
