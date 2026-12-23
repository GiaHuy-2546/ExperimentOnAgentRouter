# -*- coding: utf-8 -*-
"""Pure-Python verification suite for Resource-Efficiency v2 (no torch/numpy required)."""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def _load_pure_modules():
    pkg_name = "agentrouter_train"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [os.path.join(ROOT, pkg_name)]
        sys.modules[pkg_name] = pkg
    for mod in ("text_utils", "stats_utils", "cascade_utils"):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, os.path.join(ROOT, pkg_name, f"{mod}.py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
    rep_spec = importlib.util.spec_from_file_location("resource_v2_report", os.path.join(ROOT, "scripts", "resource_v2_report.py"))
    rep_mod = importlib.util.module_from_spec(rep_spec)
    sys.modules["resource_v2_report"] = rep_mod
    rep_spec.loader.exec_module(rep_mod)
    return (
        sys.modules[f"{pkg_name}.stats_utils"],
        sys.modules[f"{pkg_name}.cascade_utils"],
        rep_mod,
    )


_su, _cu, _rep = _load_pure_modules()
BBS = ["qwen2p5_3b", "llama3p2_3b", "phi3p5_mini", "gemma2_2b"]
ROLES = ["raw", "cot", "sc", "mad", "react_reflect", "summary"]
AGENTS = [f"BACKBONE::{b}::AGENT::{r}" for b in BBS for r in ROLES]


class TestResourceV2(unittest.TestCase):
    def test_bootstrap_pass_and_fail_and_cluster_deterministic(self):
        # Clear non-inferiority PASS (comp slightly better, tight variance)
        base = [0.60, 0.70, 0.50, 0.80] * 250
        comp_ok = [min(1.0, x + 0.01) for x in base]
        groups = [f"p{i // 4}" for i in range(len(base))]
        r1 = _su.paired_cluster_bootstrap(base, comp_ok, groups=groups, n_boot=2000, margin=2.0, seed=42)
        r2 = _su.paired_cluster_bootstrap(base, comp_ok, groups=groups, n_boot=2000, margin=2.0, seed=42)
        self.assertEqual(r1, r2)
        self.assertTrue(r1["non_inferior"])
        self.assertEqual(r1["verdict"], "PASS_NON_INFERIOR")
        self.assertEqual(r1["n_clusters"], 250)
        self.assertGreater(r1["ci_95_low_pct"], -2.0)

        # Clear FAIL (-3.5 points worse)
        comp_bad = [max(0.0, x - 0.035) for x in base]
        rb = _su.paired_cluster_bootstrap(base, comp_bad, groups=groups, n_boot=2000, margin=2.0, seed=42)
        self.assertFalse(rb["non_inferior"])
        self.assertEqual(rb["verdict"], "FAIL_REPORT_TRADEOFF")
        self.assertLessEqual(rb["ci_95_low_pct"], -2.0)

        # Honest wording guard
        claim_bad = _su.format_ci_claim("HotpotQA", rb, 90.0, latency_speedup=5.0)
        self.assertIn("does NOT establish non-inferiority", claim_bad)
        self.assertNotIn("surpass", claim_bad.lower())

        claim_ok = _su.format_ci_claim("NewsQA", r1, 92.0, latency_speedup=6.0)
        self.assertIn("is non-inferior", claim_ok)

    def test_build_candidate_pools_drops_measured_slowest(self):
        # On batch_engine.py, phi3p5_mini (0.65s) is slower than gemma2_2b (0.46s)!
        measured = {"qwen2p5_3b": 0.40, "llama3p2_3b": 0.44, "gemma2_2b": 0.46, "phi3p5_mini": 0.65}
        pools = _cu.build_candidate_pools(AGENTS, measured)
        self.assertEqual(len(pools["P24_full"]), 24)
        self.assertEqual(len(pools["P18_drop_slowest"]), 18)
        self.assertEqual(len(pools["P16_4x4"]), 16)
        self.assertEqual(len(pools["P12_fast3x4"]), 12)
        self.assertEqual(len(pools["P8_4x2"]), 8)
        self.assertEqual(len(pools["P6_fast3x2"]), 6)
        self.assertTrue(all("phi3p5_mini" not in a for a in pools["P18_drop_slowest"]))
        self.assertTrue(any("gemma2_2b" in a for a in pools["P18_drop_slowest"]))

    def test_cascade_early_exit_and_escalation(self):
        probs = [0.20, 0.18, 0.15, 0.12] + [0.35 / 20] * 20
        ans_agree = {a: "Quentin Tarantino" for a in AGENTS}
        sel, meta = _cu.select_agents_cascade_early_exit(AGENTS, probs, ans_agree, k_init=2, k_max=8, agree_thresh=0.85)
        self.assertEqual(len(sel), 2)
        self.assertTrue(meta["exited_early"])

        ans_disagree = {a: f"ans {i}" for i, a in enumerate(AGENTS)}
        sel_h, meta_h = _cu.select_agents_cascade_early_exit(AGENTS, probs, ans_disagree, k_init=2, k_max=6, agree_thresh=0.90)
        self.assertEqual(len(sel_h), 6)
        self.assertFalse(meta_h["exited_early"])

    def test_select_and_freeze_on_val_and_leakage_guard(self):
        cands = [
            {"split": "validation", "pool_name": "P24_full", "pool_agents": AGENTS, "strategy": "early_exit_cascade",
             "params": {"k_init": 2}, "val_f1_pct": 70.5, "val_avg_calls": 4.0, "val_avg_sec": 1.8},
            {"split": "validation", "pool_name": "P12_fast3x4", "pool_agents": AGENTS[:12], "strategy": "early_exit_cascade",
             "params": {"k_init": 2}, "val_f1_pct": 69.8, "val_avg_calls": 2.9, "val_avg_sec": 1.1},
            {"split": "validation", "pool_name": "P6_fast3x2", "pool_agents": AGENTS[:6], "strategy": "early_exit_cascade",
             "params": {"k_init": 2}, "val_f1_pct": 67.0, "val_avg_calls": 2.3, "val_avg_sec": 0.9},
        ]
        # Baseline val F1 = 70.5, tolerance = 1.0 -> feasible >= 69.5 -> P12_fast3x4 wins (fastest!)
        fz = _cu.select_and_freeze_on_val(cands, baseline_val_f1=70.5, val_tolerance_drop=1.0)
        self.assertTrue(fz["frozen"])
        self.assertEqual(fz["selection_split"], "validation")
        self.assertEqual(fz["chosen"]["pool_name"], "P12_fast3x4")

        # Leakage guard rejects any test row!
        with self.assertRaises(ValueError):
            _cu.select_and_freeze_on_val([dict(cands[0], test_f1_pct=99.0)], baseline_val_f1=70.5)

    def test_report_honest_for_both_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            for task, ni_pass in (("hotpotqa", False), ("newsqa", True)):
                tdir = os.path.join(tmp, task)
                os.makedirs(tdir, exist_ok=True)
                with open(os.path.join(tdir, "split_manifest.json"), "w", encoding="utf-8") as f:
                    json.dump({"task": task, "counts": {"train": 500, "val": 200, "test": 1000}}, f)
                with open(os.path.join(tdir, "measured_telemetry.json"), "w", encoding="utf-8") as f:
                    json.dump({"bb_sec_per_call": {"qwen2p5_3b": 0.4}}, f)
                with open(os.path.join(tdir, "frozen_config.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "pre_registered_margin_f1_pct": 2.0,
                        "main_cascade": {
                            "selection_rule": "min_val_sec_subject_to_val_f1>=baseline-1.0",
                            "chosen": {"pool_name": "P12_fast3x4", "pool_agents": AGENTS[:12],
                                       "params": {"k_init": 2, "k_max": 8}, "val_f1_pct": 70.0},
                        },
                    }, f)
                ni = {
                    "n_questions": 1000, "n_clusters": 1000, "margin_f1_pct": 2.0,
                    "base_mean_pct": 70.0, "comp_mean_pct": 70.2 if ni_pass else 67.5,
                    "diff_mean_pct": 0.2 if ni_pass else -2.5,
                    "ci_95_low_pct": -0.8 if ni_pass else -3.6,
                    "ci_95_high_pct": 1.2 if ni_pass else -1.4,
                    "p_non_inferiority": 0.001 if ni_pass else 0.85,
                    "non_inferior": ni_pass,
                    "verdict": "PASS_NON_INFERIOR" if ni_pass else "FAIL_REPORT_TRADEOFF",
                }
                base_m = {"f1_mean_pct": 70.0, "f1_std_pct": 0.3, "em_mean_pct": 55.0, "avg_calls": 48.0, "avg_sec_batch_est": 20.0, "avg_tokens": 35000.0}
                froz_m = {"f1_mean_pct": ni["comp_mean_pct"], "f1_std_pct": 0.4, "em_mean_pct": 54.0, "avg_calls": 3.2, "avg_sec_batch_est": 2.1, "avg_tokens": 2800.0}
                with open(os.path.join(tdir, "test_results.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "task": task, "n_test": 1000, "n_test_clusters": 1000, "seeds": [42, 43, 44],
                        "heuristics": {
                            "majority_vote_24": {"f1_pct": 68.0, "em_pct": 52.0},
                            "val_best_single_agent": {"agent_id": AGENTS[0], "f1_pct": 66.0, "em_pct": 50.0},
                            "oracle_24": {"f1_pct": 83.0, "em_pct": 70.0},
                        },
                        "methods": {
                            "baseline_original_48": base_m,
                            "baseline_original_fixed_48": base_m,
                            "zerollm_24": dict(base_m, avg_calls=24.0, avg_sec_batch_est=10.0),
                            "frozen_adaptive_top_p": dict(froz_m, avg_calls=8.0, avg_sec_batch_est=4.0),
                            "frozen_entropy_gated": dict(froz_m, avg_calls=6.0, avg_sec_batch_est=3.0),
                            "frozen_compressed_cascade": froz_m,
                        },
                        "bootstrap_comparisons": {
                            "frozen_vs_baseline_fixed": ni,
                            "zerollm_24_vs_baseline_fixed": ni,
                            "frozen_top_p_vs_baseline_fixed": ni,
                            "frozen_entropy_vs_baseline_fixed": ni,
                        },
                        "pool_appendix_fixed_rule": {},
                        "case_records_seed0": [],
                    }, f)
            out_dir = os.path.join(tmp, "rep")
            res = _rep.generate_report(
                {"hotpotqa": os.path.join(tmp, "hotpotqa"), "newsqa": os.path.join(tmp, "newsqa")},
                out_dir,
            )
            self.assertIn("does NOT establish non-inferiority", res["hotpotqa"]["claim"])
            self.assertIn("is non-inferior", res["newsqa"]["claim"])
            for fn in ("resource_v2_report.md", "resource_v2_summary.json", "table_resource_v2_acl.tex"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fn)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
