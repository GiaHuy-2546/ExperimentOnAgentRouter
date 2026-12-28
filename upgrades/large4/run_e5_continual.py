# -*- coding: utf-8 -*-
"""
Kaggle CPU #3 — Axis 2: E5 (H3 Continual Learning on Large-4 vLLM3 pool).

Uses patched:
  - `ContinualLearning/data_loader.py` (supports paper_models/validation/, NewsQA view="full")
  - `ContinualLearning/reward.py` (Consensus-Calibrated Proxy Reward, EN/VI yes/no fixed, no 0.80/0.90 bug)

Scenarios (5 seeds each):
  - C1: Domain-Flip / Interleaved Reversal (`HotpotQA <-> NewsQA`, `ViMQA <-> ViQuAD`)
  - C2: Cold-Start Model Injection (start `{Qwen2.5-7B, Llama-3-8B}` -> inject `gpt-oss-20b` & `Qwen3.5-9B`)
  - C3a: Hard Dropout WITH Fallback (top agent fails mid-stream; ALL methods have fallback!)
  - C3b: Silent Degradation (top agent starts returning wrong plausible distractor answers mid-stream!)

Methods:
  1. Static (with fallback)
  2. Global-Only Beta Bandit (0-KG)
  3. Flat LinUCB (text-only, 0-KG)
  4. KG-Abstract Beta (11 motifs)

Regimes:
  - Oracle feedback
  - Patched Label-Free Consensus-Calibrated feedback, sweeping `ε-Audit ∈ {0.0, 0.10, 0.15}`.

Usage:
  python upgrades/large4/run_e5_continual.py --out <out_dir> [--limit 0] [--seeds 5]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "upgrades"), str(REPO / "upgrades" / "continual"), str(REPO / "improved")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ContinualLearning.baselines import FlatLinUCB, StaticRouterBaseline  # noqa: E402
from ContinualLearning.data_loader import load_paper_models_dataset  # noqa: E402
from ContinualLearning.onboarding import onboard_cold_start_agent, select_stratified_probes  # noqa: E402
from ContinualLearning.reward import compute_label_free_rewards, f1_score  # noqa: E402
from kg_abstract import ContinualKGMemory  # noqa: E402
from kg_abstract.memory import GLOBAL_NODE  # noqa: E402
from large4.common import VLLM3_BACKBONES, boot_ci, fmt_ci, pct, write_json  # noqa: E402

T0 = time.time()
EPS_GRID = (0.0, 0.10, 0.15)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def _agent_id(llm: str, prompt: str = "raw") -> str:
    return f"BACKBONE::{llm}::AGENT::{prompt}"


def _make_global_only_beta(agent_ids: Sequence[str], decay: float = 0.96, gamma: float = 0.30, seed: int = 42) -> ContinualKGMemory:
    """Identical discounted Beta bandit using ONLY ROOT::GLOBAL (0 KG motifs!)."""
    return ContinualKGMemory(
        agent_ids=agent_ids,
        abstract_nodes=[GLOBAL_NODE],
        decay=decay,
        gamma=gamma,
        global_weight=1.0,
        strategy="ucb",
        seed=seed,
    )


def _recovery_time(picked: List[str], bad_set: set, start_t: int, streak: int = 5) -> int:
    consec = 0
    for off, aid in enumerate(picked[start_t:]):
        if aid not in bad_set:
            consec += 1
            if consec >= streak:
                return off - streak + 1
        else:
            consec = 0
    return max(0, len(picked) - start_t)


def _corrupt_item(item: Dict[str, Any], bad_agent: str, donor_ans: str, mode: str) -> Dict[str, Any]:
    """Return a copy where `bad_agent` either drops out (empty) or silently degrades (wrong plausible span)."""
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


def _run_stream(
    stream: List[Dict[str, Any]],
    warm_items: List[Dict[str, Any]],
    init_agents: List[str],
    regime: str,  # "oracle" | "label_free"
    eps_audit: float,
    seed: int,
    inject_events: Optional[Dict[int, List[str]]] = None,
    probe_pool: Optional[List[Dict[str, Any]]] = None,
    bad_agent_after: Optional[Tuple[int, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all 4 methods on one exact stream sequence with matched RNG/fallback/audit budget."""
    rng_audit = random.Random(seed + 1000)
    methods = ("static_fallback", "global_beta_0kg", "flat_linucb", "kg_abstract_beta")

    static = StaticRouterBaseline(init_agents)
    static.fit_offline([it["f1"] for it in warm_items])

    gbeta = _make_global_only_beta(init_agents, decay=0.95, gamma=0.30, seed=seed)
    gbeta.warm_start_offline([({GLOBAL_NODE: 1.0}, it["f1"]) for it in warm_items], weight_scale=0.15)

    lin = FlatLinUCB(init_agents, dim=24, alpha_ucb=0.35, decay=0.95)
    lin.warm_start_offline([(it["question"], it["f1"]) for it in warm_items], weight_scale=0.10)

    kgmem = ContinualKGMemory(init_agents, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed)
    kgmem.warm_start_offline([(it["motifs"]["active_nodes"], it["f1"]) for it in warm_items], weight_scale=0.15)

    active_pool = list(init_agents)
    alive_set = set(init_agents)
    f1_by_m: Dict[str, List[float]] = {m: [] for m in methods}
    picks_by_m: Dict[str, List[str]] = {m: [] for m in methods}
    calls_by_m: Dict[str, List[float]] = {m: [] for m in methods}
    groups = [it["group"] for it in stream]
    vi_non_yn = np.array([(it["dataset"] == "vimqa" and not it.get("is_yesno", False)) for it in stream], dtype=bool)
    is_vimqa = np.array([it["dataset"] == "vimqa" for it in stream], dtype=bool)

    probes = select_stratified_probes(probe_pool, n_probes=20) if probe_pool else []

    for t, it in enumerate(stream):
        # Cold-start model injection event
        if inject_events and t in inject_events:
            for new_aid in inject_events[t]:
                if new_aid not in active_pool:
                    active_pool.append(new_aid)
                    alive_set.add(new_aid)
                    gbeta.register_agent(new_aid)
                    lin.register_agent(new_aid)
                    # Register in static only if not static baseline (static cannot onboard unseen models!)
                    onboard_cold_start_agent(
                        kgmem,
                        new_aid,
                        probe_items=probes,
                        reward_fn=(lambda pi, a: pi["f1"].get(a, 0.0)) if regime == "oracle" else (
                            lambda pi, a: compute_label_free_rewards(
                                [a], pi["answers"], pi["entity_names"], pi["reading"], is_yesno=pi.get("is_yesno", False)
                            ).get(a, 0.0)
                        ),
                        use_text_prior=True,
                        probe_weight=0.35,
                    )
                    # Give equal micro-probe calibration to Global-Only Beta so comparison isolates KG motifs!
                    for pi in probes:
                        if new_aid in pi["f1"]:
                            pr = pi["f1"][new_aid] if regime == "oracle" else compute_label_free_rewards(
                                [new_aid], pi["answers"], pi["entity_names"], pi["reading"], is_yesno=pi.get("is_yesno", False)
                            ).get(new_aid, 0.0)
                            gbeta.update(new_aid, {GLOBAL_NODE: 1.0}, pr, apply_decay=False)
                            lin.update(pi["question"], new_aid, pr)

        do_audit = (rng_audit.random() < eps_audit) and (len(active_pool) >= 2)
        cands_now = [a for a in active_pool if a in it["answers"]]
        if not cands_now:
            continue

        # Helper to simulate fallback when an agent returns empty (hard dropout)
        def _execute_with_fallback(ranked_aids: List[str]) -> Tuple[str, float, float, Dict[str, float]]:
            chosen = ranked_aids[0]
            spent = 1.0
            ans_txt = it["answers"].get(chosen, "")
            # Standard fallback: if primary returns empty string, fall back to next alive ranked agent
            if not str(ans_txt).strip() and len(ranked_aids) > 1:
                fb = ranked_aids[1]
                spent = 2.0
                r_map = {chosen: 0.0}
                f1_val = it["f1"].get(fb, 0.0)
                if regime == "oracle":
                    r_map[fb] = f1_val
                else:
                    r_map[fb] = compute_label_free_rewards(
                        [fb], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)
                    ).get(fb, 0.0)
                return chosen, f1_val, spent, r_map

            # Normal execution + optional ε-Audit (calls a 2nd agent to calibrate consensus / detect silent failure!)
            f1_val = it["f1"].get(chosen, 0.0)
            if do_audit and len(ranked_aids) > 1:
                aud_peer = ranked_aids[1]
                spent = 2.0
                if regime == "oracle":
                    # Oracle audit observes both true F1s
                    r_map = {chosen: it["f1"].get(chosen, 0.0), aud_peer: it["f1"].get(aud_peer, 0.0)}
                else:
                    # Label-free ε-Audit queries peer answer(s) for consensus-calibrated MBR reward
                    peer_set = ranked_aids[: min(3, len(ranked_aids))]
                    if len(peer_set) >= 3:
                        spent = 3.0
                    ans_sub = {a: it["answers"].get(a, "") for a in peer_set}
                    r_map = compute_label_free_rewards(
                        [chosen, aud_peer],
                        ans_sub,
                        it["entity_names"],
                        it["reading"],
                        is_yesno=it.get("is_yesno", False),
                    )
                return chosen, f1_val, spent, r_map

            # No audit: single-agent reward
            if regime == "oracle":
                return chosen, f1_val, spent, {chosen: f1_val}
            r_lf = compute_label_free_rewards(
                [chosen], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)
            ).get(chosen, 0.0)
            return chosen, f1_val, spent, {chosen: r_lf}

        # 1. Static (with fallback!)
        st_rank = [a for a, _ in static.select_top_k(len(static.agent_ids)) if a in cands_now]
        if not st_rank:
            st_rank = list(cands_now)
        p_st, f1_st, c_st, _ = _execute_with_fallback(st_rank)
        f1_by_m["static_fallback"].append(f1_st)
        picks_by_m["static_fallback"].append(p_st)
        calls_by_m["static_fallback"].append(c_st)

        # 2. Global-Only Beta (0-KG)
        gb_rank = [a for a, _, _, _ in gbeta.select_top_k({GLOBAL_NODE: 1.0}, k=len(cands_now), candidate_agents=cands_now, explore=True)]
        p_gb, f1_gb, c_gb, r_gb = _execute_with_fallback(gb_rank)
        for aid_u, rv in r_gb.items():
            gbeta.update(aid_u, {GLOBAL_NODE: 1.0}, rv, apply_decay=True)
        f1_by_m["global_beta_0kg"].append(f1_gb)
        picks_by_m["global_beta_0kg"].append(p_gb)
        calls_by_m["global_beta_0kg"].append(c_gb)

        # 3. Flat LinUCB (text-only)
        ln_rank = [a for a, _ in lin.select_top_k(it["question"], k=len(cands_now), explore=True) if a in cands_now]
        if not ln_rank:
            ln_rank = list(cands_now)
        p_ln, f1_ln, c_ln, r_ln = _execute_with_fallback(ln_rank)
        for aid_u, rv in r_ln.items():
            lin.update(it["question"], aid_u, rv)
        f1_by_m["flat_linucb"].append(f1_ln)
        picks_by_m["flat_linucb"].append(p_ln)
        calls_by_m["flat_linucb"].append(c_ln)

        # 4. KG-Abstract Beta (11 motifs)
        anodes = it["motifs"]["active_nodes"]
        kg_rank = [a for a, _, _, _ in kgmem.select_top_k(anodes, k=len(cands_now), candidate_agents=cands_now, explore=True)]
        p_kg, f1_kg, c_kg, r_kg = _execute_with_fallback(kg_rank)
        for aid_u, rv in r_kg.items():
            kgmem.update(aid_u, anodes, rv, apply_decay=True)
        f1_by_m["kg_abstract_beta"].append(f1_kg)
        picks_by_m["kg_abstract_beta"].append(p_kg)
        calls_by_m["kg_abstract_beta"].append(c_kg)

    out: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        arr = np.array(f1_by_m[m], dtype=np.float64)
        rec: Dict[str, Any] = {
            "f1_arr": arr,
            "groups": groups,
            "f1": pct(arr),
            "calls": round(float(np.mean(calls_by_m[m])), 3),
        }
        if bad_agent_after is not None:
            t_bad, bad_aid = bad_agent_after
            rec["post_f1"] = pct(arr[t_bad:])
            rec["recovery_q"] = _recovery_time(picks_by_m[m], {bad_aid}, t_bad)
        if is_vimqa.any():
            rec["vimqa_all_f1"] = pct(arr[is_vimqa])
        if vi_non_yn.any():
            rec["vimqa_non_yesno_f1"] = pct(arr[vi_non_yn])
        out[m] = rec
    return out


def _aggregate_seeds(runs: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    methods = list(runs[0].keys())
    summary: Dict[str, Any] = {}
    for m in methods:
        f1s = [r[m]["f1"] for r in runs]
        calls = [r[m]["calls"] for r in runs]
        entry: Dict[str, Any] = {
            "f1_mean": round(float(np.mean(f1s)), 2),
            "f1_std": round(float(np.std(f1s)), 2),
            "calls_mean": round(float(np.mean(calls)), 3),
        }
        if "post_f1" in runs[0][m]:
            entry["post_f1_mean"] = round(float(np.mean([r[m]["post_f1"] for r in runs])), 2)
            entry["recovery_q_mean"] = round(float(np.mean([r[m]["recovery_q"] for r in runs])), 1)
        if "vimqa_non_yesno_f1" in runs[0][m]:
            entry["vimqa_non_yesno_f1_mean"] = round(float(np.mean([r[m]["vimqa_non_yesno_f1"] for r in runs])), 2)
        summary[m] = entry

    # Paired bootstrap CI on seed 0 + mean across seeds (concatenated with unique group keys)
    all_groups = []
    kg_minus_global = []
    kg_minus_static = []
    kg_minus_lin = []
    for si, r in enumerate(runs):
        all_groups.extend([f"s{si}::{g}" for g in r["kg_abstract_beta"]["groups"]])
        kg_minus_global.extend((r["kg_abstract_beta"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist())
        kg_minus_static.extend((r["kg_abstract_beta"]["f1_arr"] - r["static_fallback"]["f1_arr"]).tolist())
        kg_minus_lin.extend((r["kg_abstract_beta"]["f1_arr"] - r["flat_linucb"]["f1_arr"]).tolist())

    summary["comparisons_95ci"] = {
        "kg_minus_global_beta": boot_ci(kg_minus_global, all_groups),
        "kg_minus_static": boot_ci(kg_minus_static, all_groups),
        "kg_minus_linucb": boot_ci(kg_minus_lin, all_groups),
    }
    return summary


def _render_report(results: Dict[str, Any]) -> str:
    L = ["# Large-4 Axis 2 Report — E5 (H3 Continual Learning, Patched Reward & ε-Audit)", ""]
    for scen_name, by_reg in results["scenarios"].items():
        L += [f"## {scen_name}", "", "| Regime | ε-Audit | Static (FB) | Global Beta (0-KG) | Flat LinUCB | KG-Abstract (11) | KG - Global (95% CI) | KG - Static (95% CI) |", "| :-- | --: | --: | --: | --: | --: | :-- | :-- |"]
        for reg_key, sv in by_reg.items():
            reg, eps_s = reg_key.split("__eps_")
            c = sv["comparisons_95ci"]
            L.append(
                f"| {reg} | {eps_s} | {sv['static_fallback']['f1_mean']} | {sv['global_beta_0kg']['f1_mean']} | "
                f"{sv['flat_linucb']['f1_mean']} | {sv['kg_abstract_beta']['f1_mean']} | "
                f"{fmt_ci(c['kg_minus_global_beta'])} | {fmt_ci(c['kg_minus_static'])} |"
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

    log("Loading paper_models/validation (+ Qwen3.5-9B) ...")
    ds_map = {
        t: load_paper_models_dataset(
            t,
            repo_root=repo_root,
            split="validation",
            prompts=("raw",),
            include_llms=list(VLLM3_BACKBONES),
            include_qwen9b=True,
            limit=args.limit,
        )
        for t in ("hotpotqa", "newsqa", "vimqa", "viquad")
    }
    base_agents = [_agent_id(m) for m in VLLM3_BACKBONES]
    # Detect exact Qwen3.5-9B agent id if present
    q9_aid = None
    for it in ds_map["hotpotqa"]:
        for a in it["answers"]:
            if "qwen3p5_9b" in a:
                q9_aid = a
                break
        if q9_aid:
            break

    # Pre-split warm sets (fold == 0) vs stream sets (fold != 0)
    warm_hp = [it for it in ds_map["hotpotqa"] if it["fold"] == 0] or ds_map["hotpotqa"][: max(1, len(ds_map["hotpotqa"]) // 5)]
    rem_hp = [it for it in ds_map["hotpotqa"] if it["fold"] != 0] or ds_map["hotpotqa"]
    rem_nq = list(ds_map["newsqa"])
    warm_vm = [it for it in ds_map["vimqa"] if it["fold"] == 0] or ds_map["vimqa"][: max(1, len(ds_map["vimqa"]) // 5)]
    rem_vm = [it for it in ds_map["vimqa"] if it["fold"] != 0] or ds_map["vimqa"]
    rem_vq = list(ds_map["viquad"])

    # Helper to build silent degradation donor answers from a shifted question in same dataset
    def _corrupt_tail(items: List[Dict[str, Any]], bad_aid: str, mode: str, seed: int) -> Tuple[List[Dict[str, Any]], int]:
        rng = random.Random(seed)
        arr = list(items)
        rng.shuffle(arr)
        cut = len(arr) // 2
        out_arr = list(arr[:cut])
        for i in range(cut, len(arr)):
            donor = arr[(i + 7) % len(arr)]["answers"].get(bad_aid, "unknown")
            out_arr.append(_corrupt_item(arr[i], bad_aid, donor, mode))
        return out_arr, cut

    results: Dict[str, Any] = {"meta": {"limit": args.limit, "seeds": args.seeds, "eps_grid": list(EPS_GRID)}, "scenarios": {}}

    scenario_builders: List[Tuple[str, Callable[[int], Dict[str, Any]]]] = []

    def _c1_en(s: int):
        rng = random.Random(s)
        a, b = list(rem_hp), list(rem_nq)
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": warm_hp, "init": base_agents, "inject": None, "probe": None, "bad": None}

    def _c1_vi(s: int):
        rng = random.Random(s)
        a, b = list(rem_vm), list(rem_vq)
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": warm_vm, "init": base_agents, "inject": None, "probe": None, "bad": None}

    def _c2_inject(s: int):
        rng = random.Random(s)
        pool = list(rem_hp) + list(rem_vm)
        rng.shuffle(pool)
        t_inj = max(1, len(pool) // 3)
        inj = [a for a in [_agent_id("gpt_oss_20b"), q9_aid] if a]
        return {"stream": pool, "warm": warm_hp, "init": [_agent_id("qwen2p5_7b"), _agent_id("llama3_8b")], "inject": {t_inj: inj}, "probe": warm_vm, "bad": None}

    def _c3a_dropout(s: int):
        arr, cut = _corrupt_tail(rem_hp + rem_vm, _agent_id("gpt_oss_20b"), "hard_dropout", s)
        return {"stream": arr, "warm": warm_hp, "init": base_agents, "inject": None, "probe": None, "bad": (cut, _agent_id("gpt_oss_20b"))}

    def _c3b_silent(s: int):
        arr, cut = _corrupt_tail(rem_hp + rem_vm, _agent_id("gpt_oss_20b"), "silent_degrade", s)
        return {"stream": arr, "warm": warm_hp, "init": base_agents, "inject": None, "probe": None, "bad": (cut, _agent_id("gpt_oss_20b"))}

    scenario_builders = [
        ("C1_EN_DomainFlip_Hotpot_to_NewsQA", _c1_en),
        ("C1_VI_DomainFlip_ViMQA_to_ViQuAD", _c1_vi),
        ("C2_ColdStart_Inject_20B_and_9B", _c2_inject),
        ("C3a_HardDropout_WithFallback", _c3a_dropout),
        ("C3b_SilentDegradation", _c3b_silent),
    ]

    for sname, builder in scenario_builders:
        log(f"Running {sname} ...")
        results["scenarios"][sname] = {}
        # Oracle (eps=0 only + eps=0.10 for comparison)
        for regime, eps_vals in (("oracle", (0.0,)), ("label_free", EPS_GRID)):
            for eps in eps_vals:
                runs = []
                for si in range(args.seeds):
                    cfg = builder(42 + si)
                    runs.append(
                        _run_stream(
                            stream=cfg["stream"],
                            warm_items=cfg["warm"],
                            init_agents=cfg["init"],
                            regime=regime,
                            eps_audit=eps,
                            seed=42 + si,
                            inject_events=cfg["inject"],
                            probe_pool=cfg["probe"],
                            bad_agent_after=cfg["bad"],
                        )
                    )
                key = f"{regime}__eps_{eps:g}"
                results["scenarios"][sname][key] = _aggregate_seeds(runs)
        write_json(results, out_dir / "e5_results.json")

    (out_dir / "e5_report.md").write_text(_render_report(results), encoding="utf-8")
    log("DONE E5 Continual")


if __name__ == "__main__":
    main()
