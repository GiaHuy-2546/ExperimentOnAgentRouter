# -*- coding: utf-8 -*-
"""
ContinualLearning — Full 4-Dataset Benchmark (2,608 questions: HotpotQA, NewsQA, ViMQA, ViQuAD).

Runs 3 comprehensive multi-seed experiments (5 seeds, mean +/- std, 0 LLM calls):
  1. Stress Test 3A — Zero-Shot Cross-Dataset & Cross-Lingual Continual Transfer:
       Train ONLY on HotpotQA -> stream sequentially through NewsQA (EN) -> ViMQA (VI) -> ViQuAD (VI)
       -> re-evaluate on HotpotQA Test to measure BOTH Forward Transfer AND Catastrophic Forgetting!
  2. Stress Test 3B — Real Unseen Specialist Model Injection (ViMQA, 698 Vietnamese multi-hop questions):
       Train offline on 4 base LLMs (Qwen2.5-3B, Llama-3.2-3B, Phi-3.5-mini, Gemma-2-2B)
       -> inject genuinely unseen Vietnamese specialist `Arcee-VyLinh 3B` at test time (0 GNN retraining)!
  3. Stress Test 3C — Large-Scale Mixed-Domain Non-Stationary Agent Dropout (800q EN+VI stream,
       top-2 agents fail mid-stream at t=400).

Outputs:
  - ContinualLearning/results/multi_dataset_report.md
  - ContinualLearning/results/multi_dataset_summary.json
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ContinualLearning.baselines import FlatLinUCB, OnlineSGDRouter, StaticRouterBaseline  # noqa: E402
from ContinualLearning.data_loader import group_aware_split, load_dataset  # noqa: E402
from ContinualLearning.onboarding import onboard_cold_start_agent, select_stratified_probes  # noqa: E402
from ContinualLearning.reward import compute_label_free_rewards  # noqa: E402
from kg_abstract import ContinualKGMemory  # noqa: E402

SEEDS = [42, 123, 2024, 7, 99]


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return m, math.sqrt(max(var, 0.0))


def _agg(per_seed: Dict[str, List[Dict[str, float]]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for method, runs in per_seed.items():
        out[method] = {}
        for k in runs[0].keys():
            m, s = _mean_std([float(r[k]) for r in runs])
            out[method][k] = {"mean": round(m, 4), "std": round(s, 4)}
    return out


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


def run_exp_a_cross_dataset_transfer(
    datasets: Dict[str, List[Dict[str, Any]]],
    agent_ids: List[str],
) -> Dict[str, Any]:
    """
    Domain-Incremental Stream:
      Offline Warm-Start on HotpotQA Train (500q)
      -> Evaluate HotpotQA Test (200q, initial baseline)
      -> Continual Stream: NewsQA (510q) -> ViMQA (698q) -> ViQuAD (700q)
      -> Re-evaluate HotpotQA Test (200q, measure Backward Forgetting!)
    """
    hp_train, hp_test = group_aware_split(datasets["hotpotqa"], train_ratio=0.715, seed=42)
    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        rng = random.Random(seed)
        domain_streams = {}
        for ds_name in ("newsqa", "vimqa", "viquad"):
            arr = list(datasets[ds_name])
            rng.shuffle(arr)
            domain_streams[ds_name] = arr

        # Helper to evaluate frozen performance on HotpotQA test
        def eval_hp_static(select_fn) -> float:
            return sum(it["f1"][select_fn(it)] for it in hp_test) / len(hp_test)

        # 1. Static AgentRouter (Trained ONLY on HotpotQA)
        static = StaticRouterBaseline(agent_ids)
        static.fit_offline([it["f1"] for it in hp_train])
        hp_before = eval_hp_static(lambda it: static.select_top_k(1)[0][0])
        dom_f1 = {}
        for ds_name, st in domain_streams.items():
            dom_f1[ds_name] = sum(it["f1"][static.select_top_k(1)[0][0]] for it in st) / len(st)
        hp_after = hp_before
        per_seed["1. Static AgentRouter (HotpotQA only)"].append(
            {
                "hotpot_before": hp_before,
                "newsqa": dom_f1["newsqa"],
                "vimqa": dom_f1["vimqa"],
                "viquad": dom_f1["viquad"],
                "avg_unseen": (dom_f1["newsqa"] + dom_f1["vimqa"] + dom_f1["viquad"]) / 3.0,
                "hotpot_after": hp_after,
                "forgetting": hp_before - hp_after,
            }
        )

        # 2. Online SGD Router
        sgd = OnlineSGDRouter(agent_ids, dim=24, lr_offline=0.15, lr_online=0.25)
        sgd.fit_offline([(it["question"], it["f1"]) for it in hp_train], epochs=5)
        hp_before = eval_hp_static(lambda it: sgd.select_top_k(it["question"], 1)[0][0])
        dom_f1 = {}
        for ds_name, st in domain_streams.items():
            f1s = []
            for it in st:
                aid = sgd.select_top_k(it["question"], 1)[0][0]
                r = it["f1"][aid]
                f1s.append(r)
                sgd.update_online(it["question"], aid, r)
            dom_f1[ds_name] = sum(f1s) / len(f1s)
        hp_after = eval_hp_static(lambda it: sgd.select_top_k(it["question"], 1)[0][0])
        per_seed["2. Online SGD Router"].append(
            {
                "hotpot_before": hp_before,
                "newsqa": dom_f1["newsqa"],
                "vimqa": dom_f1["vimqa"],
                "viquad": dom_f1["viquad"],
                "avg_unseen": (dom_f1["newsqa"] + dom_f1["vimqa"] + dom_f1["viquad"]) / 3.0,
                "hotpot_after": hp_after,
                "forgetting": hp_before - hp_after,
            }
        )

        # 3. Flat LinUCB (Text-Only, No KG)
        linucb = FlatLinUCB(agent_ids, dim=24, alpha_ucb=0.40, decay=0.96)
        linucb.warm_start_offline([(it["question"], it["f1"]) for it in hp_train], weight_scale=0.10)
        hp_before = eval_hp_static(lambda it: linucb.select_top_k(it["question"], 1, explore=False)[0][0])
        dom_f1 = {}
        for ds_name, st in domain_streams.items():
            f1s = []
            for it in st:
                aid = linucb.select_top_k(it["question"], 1, explore=True)[0][0]
                r = it["f1"][aid]
                f1s.append(r)
                linucb.update(it["question"], aid, r)
            dom_f1[ds_name] = sum(f1s) / len(f1s)
        hp_after = eval_hp_static(lambda it: linucb.select_top_k(it["question"], 1, explore=False)[0][0])
        per_seed["3. Flat LinUCB (Text-Only, No KG)"].append(
            {
                "hotpot_before": hp_before,
                "newsqa": dom_f1["newsqa"],
                "vimqa": dom_f1["vimqa"],
                "viquad": dom_f1["viquad"],
                "avg_unseen": (dom_f1["newsqa"] + dom_f1["vimqa"] + dom_f1["viquad"]) / 3.0,
                "hotpot_after": hp_after,
                "forgetting": hp_before - hp_after,
            }
        )

        # 4. Track #3 KG Memory — Zero-Shot Static (No online updates)
        mem_zs = ContinualKGMemory(agent_ids, decay=1.0, gamma=0.0, global_weight=0.35, seed=seed)
        mem_zs.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in hp_train], weight_scale=0.15)
        hp_before = eval_hp_static(lambda it: mem_zs.select_top_k(it["motifs"]["active_nodes"], 1, explore=False)[0][0])
        dom_f1 = {}
        for ds_name, st in domain_streams.items():
            dom_f1[ds_name] = (
                sum(it["f1"][mem_zs.select_top_k(it["motifs"]["active_nodes"], 1, explore=False)[0][0]] for it in st)
                / len(st)
            )
        per_seed["4. Track3 KG Memory (Zero-Shot Static)"].append(
            {
                "hotpot_before": hp_before,
                "newsqa": dom_f1["newsqa"],
                "vimqa": dom_f1["vimqa"],
                "viquad": dom_f1["viquad"],
                "avg_unseen": (dom_f1["newsqa"] + dom_f1["vimqa"] + dom_f1["viquad"]) / 3.0,
                "hotpot_after": hp_before,
                "forgetting": 0.0,
            }
        )

        # 5 & 6. Track #3 Continual KG Memory (Online Oracle & Label-Free)
        for label, rmode in [
            ("5. Track3 KG Memory (Online Oracle, lambda=0.95)", "oracle"),
            ("6. Track3 KG Memory (Online Label-Free, 0 Labels)", "label_free"),
        ]:
            mem = ContinualKGMemory(agent_ids, decay=0.95, gamma=0.30, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in hp_train], weight_scale=0.10)
            hp_before = eval_hp_static(lambda it: mem.select_top_k(it["motifs"]["active_nodes"], 1, explore=False)[0][0])
            dom_f1 = {}
            for ds_name, st in domain_streams.items():
                f1s = []
                for it in st:
                    active = it["motifs"]["active_nodes"]
                    ranked = mem.score_agents(active, explore=True)
                    aid, _, _, sigma = ranked[0]
                    r = it["f1"][aid]
                    f1s.append(r)
                    if rmode == "oracle":
                        mem.update(aid, active, r, apply_decay=True)
                    else:
                        sel = [ranked[0][0], ranked[1][0]] if (sigma >= 0.08 and len(ranked) >= 2) else [aid]
                        lfr = compute_label_free_rewards(sel, it["answers"], it["entity_names"], it["context"])
                        for a, rh in lfr.items():
                            mem.update(a, active, rh, apply_decay=True)
                dom_f1[ds_name] = sum(f1s) / len(f1s)
            hp_after = eval_hp_static(lambda it: mem.select_top_k(it["motifs"]["active_nodes"], 1, explore=False)[0][0])
            per_seed[label].append(
                {
                    "hotpot_before": hp_before,
                    "newsqa": dom_f1["newsqa"],
                    "vimqa": dom_f1["vimqa"],
                    "viquad": dom_f1["viquad"],
                    "avg_unseen": (dom_f1["newsqa"] + dom_f1["vimqa"] + dom_f1["viquad"]) / 3.0,
                    "hotpot_after": hp_after,
                    "forgetting": hp_before - hp_after,
                }
            )

    return _agg(per_seed)


def run_exp_b_real_vylinh_cold_start() -> Dict[str, Any]:
    """
    REAL Unseen Specialist Model Injection on Vietnamese ViMQA (698q):
      - Offline pool: 4 base LLMs x 6 strategies (24 agents)
      - Cold-start unseen specialist injected at test time: `Arcee-VyLinh 3B` (`raw` + `reason`)
    """
    vimqa_all = load_dataset("vimqa", view="graph", include_reason=True, include_extra_llms=True)
    all_aids = sorted(vimqa_all[0]["f1"].keys())
    vylinh_agents = [a for a in all_aids if "vylinh_3b" in a]
    base_agents = [a for a in all_aids if "vylinh_3b" not in a]
    vylinh_set = set(vylinh_agents)

    # Check actual standalone F1 of VyLinh vs best base agent on ViMQA
    avg_all = {a: sum(it["f1"][a] for it in vimqa_all) / len(vimqa_all) for a in all_aids}
    best_base = max(base_agents, key=lambda a: avg_all[a])
    best_vylinh = max(vylinh_agents, key=lambda a: avg_all[a])

    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for seed in SEEDS:
        train_vi, test_vi = group_aware_split(vimqa_all, train_ratio=0.50, seed=seed)
        probes = select_stratified_probes(train_vi, n_probes=30)

        # 1. Static (4 base LLMs only — cannot use VyLinh without retraining)
        static = StaticRouterBaseline(base_agents)
        static.fit_offline([{a: it["f1"][a] for a in base_agents} for it in train_vi])
        f1s = [it["f1"][static.select_top_k(1)[0][0]] for it in test_vi]
        per_seed["Static (4 Base LLMs, No VyLinh)"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last100_f1": sum(f1s[-100:]) / 100, "vylinh_picks": 0}
        )

        # 2. Online SGD + VyLinh injected
        sgd = OnlineSGDRouter(base_agents, dim=24, lr_offline=0.15, lr_online=0.30)
        sgd.fit_offline([(it["question"], {a: it["f1"][a] for a in base_agents}) for it in train_vi], epochs=5)
        for va in vylinh_agents:
            sgd.register_agent(va)
        f1s, vp = [], 0
        for it in test_vi:
            aid = sgd.select_top_k(it["question"], 1)[0][0]
            vp += int(aid in vylinh_set)
            r = it["f1"][aid]
            f1s.append(r)
            sgd.update_online(it["question"], aid, r)
        per_seed["Online SGD + VyLinh Injected"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last100_f1": sum(f1s[-100:]) / 100, "vylinh_picks": vp}
        )

        # 3. Flat LinUCB + VyLinh injected
        linucb = FlatLinUCB(base_agents, dim=24, alpha_ucb=0.45, decay=0.96)
        linucb.warm_start_offline([(it["question"], {a: it["f1"][a] for a in base_agents}) for it in train_vi], weight_scale=0.10)
        for va in vylinh_agents:
            linucb.register_agent(va)
        f1s, vp = [], 0
        for it in test_vi:
            aid = linucb.select_top_k(it["question"], 1, explore=True)[0][0]
            vp += int(aid in vylinh_set)
            r = it["f1"][aid]
            f1s.append(r)
            linucb.update(it["question"], aid, r)
        per_seed["Flat LinUCB + VyLinh Injected"].append(
            {"cum_f1": sum(f1s) / len(f1s), "last100_f1": sum(f1s[-100:]) / 100, "vylinh_picks": vp}
        )

        # 4 & 5. Track #3 KG Memory + VyLinh Micro-Probe (Oracle & Label-Free)
        for label, rmode in [
            ("Track3 KG Memory + VyLinh (Oracle + 30 Probes)", "oracle"),
            ("Track3 KG Memory + VyLinh (Label-Free, 0 Labels)", "label_free"),
        ]:
            mem = ContinualKGMemory(base_agents, decay=0.95, gamma=0.35, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], {a: it["f1"][a] for a in base_agents}) for it in train_vi], weight_scale=0.10)
            for va in vylinh_agents:
                rfn = (
                    (lambda item, aid: item["f1"][aid])
                    if rmode == "oracle"
                    else (lambda item, aid: compute_label_free_rewards([aid], item["answers"], item["entity_names"], item["context"])[aid])
                )
                onboard_cold_start_agent(mem, va, probe_items=probes, reward_fn=rfn, use_text_prior=True, probe_weight=0.45)

            f1s, vp = [], 0
            for it in test_vi:
                active = it["motifs"]["active_nodes"]
                ranked = mem.score_agents(active, explore=True)
                aid, _, _, sigma = ranked[0]
                vp += int(aid in vylinh_set)
                r = it["f1"][aid]
                f1s.append(r)
                if rmode == "oracle":
                    mem.update(aid, active, r, apply_decay=True)
                else:
                    sel = [ranked[0][0], ranked[1][0]] if (sigma >= 0.08 and len(ranked) >= 2) else [aid]
                    lfr = compute_label_free_rewards(sel, it["answers"], it["entity_names"], it["context"])
                    for a, rh in lfr.items():
                        mem.update(a, active, rh, apply_decay=True)
            per_seed[label].append(
                {"cum_f1": sum(f1s) / len(f1s), "last100_f1": sum(f1s[-100:]) / 100, "vylinh_picks": vp}
            )

    return {
        "vylinh_agents": vylinh_agents,
        "best_base_agent": f"{best_base} ({avg_all[best_base]*100:.2f}% F1)",
        "best_vylinh_agent": f"{best_vylinh} ({avg_all[best_vylinh]*100:.2f}% F1)",
        "test_size": len(test_vi),
        "methods": _agg(per_seed),
    }


def run_exp_c_mixed_dropout(
    datasets: Dict[str, List[Dict[str, Any]]],
    agent_ids: List[str],
) -> Dict[str, Any]:
    """Large-scale 800-question mixed EN+VI dropout stream (top-2 agents die at t=400)."""
    pool_train, pool_test = [], []
    for ds_name, items in datasets.items():
        tr, te = group_aware_split(items, train_ratio=0.68, seed=42)
        pool_train.extend(tr)
        pool_test.extend(te)

    avg_tr = {a: sum(it["f1"][a] for it in pool_train) / len(pool_train) for a in agent_ids}
    top2 = [a for a, _ in sorted(avg_tr.items(), key=lambda x: x[1], reverse=True)[:2]]
    dead_set = set(top2)

    per_seed: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    dropout_at = len(pool_test) // 2

    for seed in SEEDS:
        rng = random.Random(seed)
        stream = list(pool_test)
        rng.shuffle(stream)

        # 1. Static
        static = StaticRouterBaseline(agent_ids)
        static.fit_offline([it["f1"] for it in pool_train])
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

        # 2. Flat LinUCB
        linucb = FlatLinUCB(agent_ids, dim=24, alpha_ucb=0.45, decay=0.94)
        linucb.warm_start_offline([(it["question"], it["f1"]) for it in pool_train], weight_scale=0.05)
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

        # 3 & 4. Track #3 Oracle & Label-Free
        for label, rmode in [
            ("Track3 KG Memory (Oracle, lambda=0.92)", "oracle"),
            ("Track3 KG Memory (Label-Free, lambda=0.92)", "label_free"),
        ]:
            mem = ContinualKGMemory(agent_ids, decay=0.92, gamma=0.35, global_weight=0.35, seed=seed)
            mem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in pool_train], weight_scale=0.05)
            picks, f1s = [], []
            for t, it in enumerate(stream):
                active = it["motifs"]["active_nodes"]
                ranked = mem.score_agents(active, explore=True)
                aid, _, _, sigma = ranked[0]
                picks.append(aid)
                is_dead = (t >= dropout_at) and (aid in dead_set)
                r = 0.0 if is_dead else it["f1"][aid]
                f1s.append(r)
                if rmode == "oracle":
                    mem.update(aid, active, r, apply_decay=True)
                else:
                    sel = [ranked[0][0], ranked[1][0]] if (sigma >= 0.08 and len(ranked) >= 2) else [aid]
                    live_ans = {a: ("" if (t >= dropout_at and a in dead_set) else it["answers"][a]) for a in sel}
                    lfr = compute_label_free_rewards(sel, live_ans, it["entity_names"], it["context"])
                    for a, rh in lfr.items():
                        mem.update(a, active, rh, apply_decay=True)
            per_seed[label].append(
                {
                    "pre_f1": sum(f1s[:dropout_at]) / dropout_at,
                    "post_f1": sum(f1s[dropout_at:]) / (len(f1s) - dropout_at),
                    "dead_picks_post": sum(1 for a in picks[dropout_at:] if a in dead_set),
                    "recovery_queries": _recovery_time(picks, dead_set, dropout_at),
                }
            )

    return {
        "stream_len": len(pool_test),
        "dropout_at": dropout_at,
        "disabled_agents": top2,
        "methods": _agg(per_seed),
    }


def _pct(d: Dict[str, float]) -> str:
    return f"{d['mean']*100:.2f} ± {d['std']*100:.2f}%"


def _num(d: Dict[str, float], dec: int = 1) -> str:
    return f"{d['mean']:.{dec}f} ± {d['std']:.{dec}f}"


def main() -> None:
    print("Loading 4 datasets from data/agentrouter_llm_data/ ...")
    datasets = {ds: load_dataset(ds) for ds in ("hotpotqa", "newsqa", "vimqa", "viquad")}
    total_q = sum(len(v) for v in datasets.values())
    agent_ids = sorted(datasets["hotpotqa"][0]["f1"].keys())
    print(f"Loaded {total_q} total questions across 4 datasets ({ {k: len(v) for k, v in datasets.items()} }), {len(agent_ids)} base agents.")

    exp_a = run_exp_a_cross_dataset_transfer(datasets, agent_ids)
    exp_b = run_exp_b_real_vylinh_cold_start()
    exp_c = run_exp_c_mixed_dropout(datasets, agent_ids)

    lines = [
        "# Báo cáo Thực nghiệm Tổng hợp 4 Bộ dữ liệu — Track #3 (`ContinualLearning`)\n",
        f"**Tổng dữ liệu:** `2,608` câu hỏi (`HotpotQA` 700 · `NewsQA` 510 · `ViMQA` 698 · `ViQuAD` 700), **24 tác tử cơ bản** (+ **Arcee-VyLinh 3B** trên ViMQA).  ",
        f"**Đánh giá:** 5 seeds `{SEEDS}` (`mean ± std`), chia theo `group` chống lộ bài đọc, chuẩn hóa đúng/sai tiếng Việt trên ViMQA.\n",
        "---\n",
        "## 1. Stress Test 3A — Chuyển giao Liên miền & Liên ngôn ngữ (`HotpotQA → NewsQA → ViMQA → ViQuAD`)\n",
        "Khởi tạo **chỉ trên HotpotQA (500 câu)**, sau đó cho chạy tuần tự qua 3 miền chưa gặp (`NewsQA` → `ViMQA` → `ViQuAD`, tổng 1,908 câu), cuối cùng kiểm tra lại trên `HotpotQA Test` để đo **Forgetting**.\n",
        "| Phương pháp | Hotpot (Trước) | NewsQA (EN) | ViMQA (VI) | ViQuAD (VI) | **TB 3 miền mới** | Hotpot (Sau) | Forgetting ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in exp_a.items():
        lines.append(
            f"| {name} | {_pct(m['hotpot_before'])} | {_pct(m['newsqa'])} | {_pct(m['vimqa'])} | "
            f"{_pct(m['viquad'])} | **{_pct(m['avg_unseen'])}** | {_pct(m['hotpot_after'])} | {m['forgetting']['mean']*100:+.2f}% |"
        )

    lines += [
        "\n## 2. Stress Test 3B — Tiêm Tác tử Chuyên biệt Tiếng Việt Mới (`Arcee-VyLinh 3B` trên ViMQA)\n",
        f"* Tác tử mạnh nhất trong 4 LLM gốc: `{exp_b['best_base_agent']}`  ",
        f"* Tác tử mới được tiêm lúc test (0 train lại GNN): `{exp_b['best_vylinh_agent']}`  ",
        f"* Tập test ViMQA (chia theo `group`): `{exp_b['test_size']}` câu × 5 seeds\n",
        "| Phương pháp | Cum F1 | Last-100 F1 | Số lần chọn VyLinh 3B |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, m in exp_b["methods"].items():
        lines.append(f"| {name} | {_pct(m['cum_f1'])} | {_pct(m['last100_f1'])} | {_num(m['vylinh_picks'], 1)} |")

    lines += [
        f"\n## 3. Stress Test 3C — Agent Dropout Quy mô lớn trên Luồng Hỗn hợp 4 Bộ ({exp_c['stream_len']} câu EN+VI, tắt Top-2 tại $t={exp_c['dropout_at']}$)\n",
        f"* 2 tác tử bị tắt giữa luồng: `{exp_c['disabled_agents']}`\n",
        "| Phương pháp | Pre-Dropout F1 | **Post-Dropout F1** | Gọi nhầm agent chết ↓ | Thời gian phục hồi (câu) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in exp_c["methods"].items():
        lines.append(
            f"| {name} | {_pct(m['pre_f1'])} | **{_pct(m['post_f1'])}** | "
            f"{_num(m['dead_picks_post'], 1)} | {_num(m['recovery_queries'], 1)} |"
        )

    out_dir = ROOT_DIR / "ContinualLearning" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multi_dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "multi_dataset_summary.json").write_text(
        json.dumps(
            {"seeds": SEEDS, "exp_a_cross_dataset": exp_a, "exp_b_vylinh_cold_start": exp_b, "exp_c_mixed_dropout": exp_c},
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + (out_dir / "multi_dataset_report.md").read_text(encoding="utf-8"))
    print(f"[Saved] {out_dir / 'multi_dataset_report.md'} & {out_dir / 'multi_dataset_summary.json'}")


if __name__ == "__main__":
    main()
