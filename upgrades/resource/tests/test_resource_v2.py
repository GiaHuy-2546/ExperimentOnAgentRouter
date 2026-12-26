# -*- coding: utf-8 -*-
"""Pure-Python verification suite for Resource-Efficiency v2 (no torch/numpy required)."""
import ast
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import types
import unittest
import zipfile

OWN = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(OWN, "..", "..", "improved"))
sys.path[:0] = [OWN, ROOT]


def _load_pure_modules():
    pkg_name = "agentrouter_train"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [os.path.join(ROOT, pkg_name)]
        sys.modules[pkg_name] = pkg
    for mod in ("text_utils",):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, os.path.join(ROOT, pkg_name, f"{mod}.py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
    rep_spec = importlib.util.spec_from_file_location("resource_v2_report", os.path.join(OWN, "scripts", "resource_v2_report.py"))
    rep_mod = importlib.util.module_from_spec(rep_spec)
    sys.modules["resource_v2_report"] = rep_mod
    rep_spec.loader.exec_module(rep_mod)

    # Stub lightweight modules so run_resource_v2 imports cleanly without torch/numpy/regex
    if f"{pkg_name}.batch_prompts" not in sys.modules:
        bp = types.ModuleType(f"{pkg_name}.batch_prompts")
        bp.BASE_LLMS = ("qwen2p5_3b", "llama3p2_3b", "phi3p5_mini", "gemma2_2b")
        bp.SETTINGS = ("raw", "cot", "sc", "mad", "react_reflect", "summary")
        bp.agent_id = lambda llm, s: f"BACKBONE::{llm}::AGENT::{s}"
        sys.modules[f"{pkg_name}.batch_prompts"] = bp
    if f"{pkg_name}.evidence" not in sys.modules:
        ev = types.ModuleType(f"{pkg_name}.evidence")
        ev.build_views = lambda *a, **kw: {}
        ev.evidence_kept = lambda *a, **kw: True
        sys.modules[f"{pkg_name}.evidence"] = ev

    run_spec = importlib.util.spec_from_file_location("run_resource_v2", os.path.join(OWN, "scripts", "run_resource_v2.py"))
    run_mod = importlib.util.module_from_spec(run_spec)
    sys.modules["run_resource_v2"] = run_mod
    run_spec.loader.exec_module(run_mod)
    return (
        importlib.import_module("resource_lib.stats_utils"),
        importlib.import_module("resource_lib.cascade_utils"),
        rep_mod,
        run_mod,
    )


_su, _cu, _rep, _run = _load_pure_modules()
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

    def test_restore_from_resume_dir_and_zip_preserves_newer_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Directory resume source (with nested Kaggle-style prefix + ignored folders)
            src_dir = os.path.join(tmp, "prev_mount", "kaggle", "working", "work_hotpotqa_full")
            os.makedirs(os.path.join(src_dir, "hotpotqa"), exist_ok=True)
            os.makedirs(os.path.join(src_dir, "answers"), exist_ok=True)
            os.makedirs(os.path.join(src_dir, "logs"), exist_ok=True)
            os.makedirs(os.path.join(src_dir, "report"), exist_ok=True)

            with open(os.path.join(src_dir, "hotpotqa", "questions.json"), "w", encoding="utf-8") as f:
                f.write('[{"qid":"q1"}]')
            with open(os.path.join(src_dir, "answers", "qwen2p5_3b__01.jsonl"), "w", encoding="utf-8") as f:
                f.write('{"task":"hotpotqa","qid":"q1"}\n')
            with open(os.path.join(src_dir, "frozen_config.json"), "w", encoding="utf-8") as f:
                f.write('{"from":"dir_old"}')
            with open(os.path.join(src_dir, "bench_partial_qwen2p5_3b.json"), "w", encoding="utf-8") as f:
                f.write('{"backbone":"qwen2p5_3b"}')
            # Should be ignored
            with open(os.path.join(src_dir, "logs", "worker.log"), "w", encoding="utf-8") as f:
                f.write("log")
            with open(os.path.join(src_dir, "report", "frozen_config.json"), "w", encoding="utf-8") as f:
                f.write('{"from":"ignored_report"}')

            old_ts = time.time() - 3600
            for root_p, _, files in os.walk(src_dir):
                for fn in files:
                    os.utime(os.path.join(root_p, fn), (old_ts, old_ts))

            dst_dir = os.path.join(tmp, "local_work")
            os.makedirs(dst_dir, exist_ok=True)
            # Pre-create a newer local frozen_config.json that MUST NOT be overwritten
            local_frozen = os.path.join(dst_dir, "frozen_config.json")
            with open(local_frozen, "w", encoding="utf-8") as f:
                f.write('{"from":"local_new"}')

            st_dir = _run.restore_from_resume(os.path.join(tmp, "prev_mount"), dst_dir)
            self.assertEqual(st_dir["kind"], "dir")
            self.assertEqual(st_dir["restored"], 3)
            self.assertEqual(st_dir["skipped_newer"], 1)
            self.assertTrue(os.path.exists(os.path.join(dst_dir, "hotpotqa", "questions.json")))
            self.assertTrue(os.path.exists(os.path.join(dst_dir, "answers", "qwen2p5_3b__01.jsonl")))
            self.assertTrue(os.path.exists(os.path.join(dst_dir, "bench_partial_qwen2p5_3b.json")))
            self.assertFalse(os.path.exists(os.path.join(dst_dir, "logs", "worker.log")))
            with open(local_frozen, encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"from":"local_new"}')

            # 2. Zip resume source
            zip_path = os.path.join(tmp, "resource_v2_hotpotqa_FULL.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zi_old = zipfile.ZipInfo("kaggle/working/work_hotpotqa_full/frozen_config.json", (2024, 1, 1, 0, 0, 0))
                zf.writestr(zi_old, '{"from":"zip_old"}')
                zi_ok = zipfile.ZipInfo("kaggle/working/work_hotpotqa_full/test_results.json", (2024, 1, 1, 0, 0, 0))
                zf.writestr(zi_ok, '{"task":"hotpotqa"}')
                zi_ans = zipfile.ZipInfo("kaggle/working/work_hotpotqa_full/answers/gemma2_2b__01.jsonl", (2024, 1, 1, 0, 0, 0))
                zf.writestr(zi_ans, '{"task":"hotpotqa","qid":"q2"}\n')
                zi_ign = zipfile.ZipInfo("kaggle/working/work_hotpotqa_full/report/test_results.json", (2024, 1, 1, 0, 0, 0))
                zf.writestr(zi_ign, '{"ignored":true}')

            dst_zip = os.path.join(tmp, "local_zip_work")
            os.makedirs(dst_zip, exist_ok=True)
            local_frozen_z = os.path.join(dst_zip, "frozen_config.json")
            with open(local_frozen_z, "w", encoding="utf-8") as f:
                f.write('{"from":"local_newer_than_zip"}')

            st_zip = _run.restore_from_resume(zip_path, dst_zip)
            self.assertEqual(st_zip["kind"], "zip")
            self.assertEqual(st_zip["restored"], 2)
            self.assertEqual(st_zip["skipped_newer"], 1)
            self.assertTrue(os.path.exists(os.path.join(dst_zip, "test_results.json")))
            self.assertTrue(os.path.exists(os.path.join(dst_zip, "answers", "gemma2_2b__01.jsonl")))
            with open(local_frozen_z, encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"from":"local_newer_than_zip"}')

    def test_have_answers_and_add_chunks_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            ans_dir = os.path.join(tmp, "answers")
            os.makedirs(ans_dir, exist_ok=True)
            # Mark q1/raw and q2/cot already completed for qwen2p5_3b on hotpotqa/graph/direct
            with open(os.path.join(ans_dir, "qwen2p5_3b__part1.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"task": "hotpotqa", "qid": "q1", "llm": "qwen2p5_3b", "set": "raw", "view": "graph", "kind": "direct"}) + "\n")
                f.write(json.dumps({"task": "hotpotqa", "qid": "q2", "llm": "qwen2p5_3b", "set": "cot", "view": "graph", "kind": "direct"}) + "\n")
                # Corrupt trailing line (simulate hard kill mid-write) must be ignored cleanly
                f.write('{"task":"hotpotqa","qid":"q3"\n')

            have = _run._have_answers(tmp, "hotpotqa")
            self.assertEqual(len(have), 2)
            added = _run._add_chunks(tmp, "hotpotqa", ["q1", "q2"], "direct", "qwen2p5_3b", "graph", ["raw", "cot"], 1, have)
            self.assertEqual(added, 1)
            jpath = os.path.join(tmp, "jobs", "qwen2p5_3b", "01_hotpotqa_direct_graph_00.json")
            job = json.load(open(jpath, encoding="utf-8"))
            self.assertEqual([tuple(x) for x in job["items"]], [("q2", "raw"), ("q1", "cot")])

            # When all items are already answered, 0 chunks queued
            with open(os.path.join(ans_dir, "qwen2p5_3b__part2.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"task": "hotpotqa", "qid": "q2", "llm": "qwen2p5_3b", "set": "raw", "view": "graph", "kind": "direct"}) + "\n")
                f.write(json.dumps({"task": "hotpotqa", "qid": "q1", "llm": "qwen2p5_3b", "set": "cot", "view": "graph", "kind": "direct"}) + "\n")
            have2 = _run._have_answers(tmp, "hotpotqa")
            self.assertEqual(_run._add_chunks(tmp, "hotpotqa", ["q1", "q2"], "direct", "qwen2p5_3b", "graph", ["raw", "cot"], 1, have2), 0)

    def test_run_status_paused_vs_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paused = _run._write_status(tmp, "PAUSED_STAGE2_LLM", False, task="hotpotqa", remaining_chunks=5, extract_done=True)
            sp = os.path.join(tmp, "run_status.json")
            self.assertTrue(os.path.exists(sp))
            loaded_p = json.load(open(sp, encoding="utf-8"))
            self.assertEqual(paused["state"], "PAUSED_STAGE2_LLM")
            self.assertFalse(loaded_p["complete"])
            self.assertEqual(loaded_p["remaining_chunks"], 5)

            done = _run._write_status(tmp, "COMPLETED", True, task="hotpotqa", mode="FULL")
            loaded_d = json.load(open(sp, encoding="utf-8"))
            self.assertEqual(done["state"], "COMPLETED")
            self.assertTrue(loaded_d["complete"])
            self.assertEqual(loaded_d["mode"], "FULL")

    def test_real_bench_worker_inits_cuda_before_reset_peak_stats(self):
        src_path = os.path.join(OWN, "scripts", "run_resource_v2.py")
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        m = re.search(r"f\.write\(r'''(.*?)'''\)", src, re.S)
        self.assertIsNotNone(m, "Embedded _real_bench_worker.py not found")
        worker_src = m.group(1)
        tree = ast.parse(worker_src, filename="_real_bench_worker.py")

        set_dev_lines = []
        empty_lines = []
        reset_peak_lines = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "set_device":
                    set_dev_lines.append(node.lineno)
                elif attr == "empty":
                    empty_lines.append(node.lineno)
                elif attr == "reset_peak_memory_stats":
                    reset_peak_lines.append(node.lineno)

        self.assertTrue(set_dev_lines, "Expected torch.cuda.set_device call")
        self.assertTrue(empty_lines, "Expected torch.empty CUDA context init call")
        self.assertTrue(reset_peak_lines, "Expected reset_peak_memory_stats call")
        self.assertLess(min(set_dev_lines), min(reset_peak_lines))
        self.assertLess(min(empty_lines), min(reset_peak_lines))
        self.assertIn('reset_peak_memory_stats(torch.device("cuda:0"))', worker_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
