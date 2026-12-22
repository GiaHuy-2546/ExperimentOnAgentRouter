# -*- coding: utf-8 -*-
"""Pure-Python unit tests for resource-efficiency utilities (no torch/numpy required)."""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def _load_modules_standalone():
    """Load text_utils, routing_utils, and resource_analysis without triggering __init__.py."""
    pkg_name = "agentrouter_train"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [os.path.join(ROOT, pkg_name)]
        sys.modules[pkg_name] = pkg
    for mod in ("text_utils", "routing_utils"):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            path = os.path.join(ROOT, pkg_name, f"{mod}.py")
            spec = importlib.util.spec_from_file_location(full, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
    ra_path = os.path.join(ROOT, "scripts", "resource_analysis.py")
    ra_spec = importlib.util.spec_from_file_location("resource_analysis", ra_path)
    ra_mod = importlib.util.module_from_spec(ra_spec)
    sys.modules["resource_analysis"] = ra_mod
    ra_spec.loader.exec_module(ra_mod)
    return sys.modules[f"{pkg_name}.routing_utils"], ra_mod


_ru, _ra = _load_modules_standalone()
agent_call_latency_sec = _ru.agent_call_latency_sec
build_active_agent_mask = _ru.build_active_agent_mask
estimate_query_tokens = _ru.estimate_query_tokens
normalized_agent_cost_vector = _ru.normalized_agent_cost_vector
pool_vram_gb = _ru.pool_vram_gb
query_latency_fraction = _ru.query_latency_fraction
query_latency_sec = _ru.query_latency_sec
select_agents_adaptive_top_p = _ru.select_agents_adaptive_top_p
select_agents_cascade_early_exit = _ru.select_agents_cascade_early_exit
select_agents_diverse_order = _ru.select_agents_diverse_order
select_agents_entropy_gated = _ru.select_agents_entropy_gated
val_guided_cost_utility_prune = _ru.val_guided_cost_utility_prune

BBS = ["qwen2p5_3b", "llama3p2_3b", "phi3p5_mini", "gemma2_2b"]
ROLES = ["raw", "cot", "sc", "mad", "react_reflect", "summary"]
AGENTS = [f"BACKBONE::{bb}::AGENT::{r}" for bb in BBS for r in ROLES]


class TestResourceEfficiencyUtils(unittest.TestCase):
    def test_build_active_agent_mask(self):
        m_no_gemma = build_active_agent_mask(AGENTS, exclude_backbones=["gemma2_2b"])
        self.assertEqual(sum(m_no_gemma), 18)
        for ag, keep in zip(AGENTS, m_no_gemma):
            if "gemma2_2b" in ag:
                self.assertFalse(keep)
            else:
                self.assertTrue(keep)

        m_12 = build_active_agent_mask(AGENTS, exclude_backbones=["gemma2_2b"], exclude_roles=["mad", "summary"])
        self.assertEqual(sum(m_12), 12)

        allow = [AGENTS[0], AGENTS[6], AGENTS[12]]
        m_allow = build_active_agent_mask(AGENTS, allowed_agents=allow)
        self.assertEqual(sum(m_allow), 3)

        with self.assertRaises(ValueError):
            build_active_agent_mask(AGENTS, exclude_backbones=BBS)

    def test_cost_latency_tokens_vram(self):
        c1d = normalized_agent_cost_vector(AGENTS, use_strategy_mult=False)
        c2d = normalized_agent_cost_vector(AGENTS, use_strategy_mult=True)
        self.assertEqual(len(c1d), 24)
        self.assertEqual(len(c2d), 24)
        self.assertAlmostEqual(max(c1d), 1.0, places=6)
        self.assertAlmostEqual(max(c2d), 1.0, places=6)
        # mad must be strictly more expensive than raw on same backbone in 2D mode
        idx_q_raw = AGENTS.index("BACKBONE::qwen2p5_3b::AGENT::raw")
        idx_q_mad = AGENTS.index("BACKBONE::qwen2p5_3b::AGENT::mad")
        self.assertEqual(c1d[idx_q_raw], c1d[idx_q_mad])
        self.assertGreater(c2d[idx_q_mad], c2d[idx_q_raw])

        # Latency seconds & graph overhead
        lat_zero = query_latency_sec([AGENTS[idx_q_raw]], use_strategy_mult=True, graph_build_sec=0.04)
        lat_llm = query_latency_sec([AGENTS[idx_q_raw]], use_strategy_mult=True, graph_build_sec=4.28)
        self.assertGreater(lat_llm, lat_zero + 4.0)
        self.assertGreater(agent_call_latency_sec(AGENTS[idx_q_mad], use_strategy_mult=True),
                           agent_call_latency_sec(AGENTS[idx_q_raw], use_strategy_mult=True))

        # Token estimate
        ans = {AGENTS[idx_q_raw]: "Paris France"}
        tok0 = estimate_query_tokens([AGENTS[idx_q_raw]], ans, graph_llm_calls=0)
        tok24 = estimate_query_tokens([AGENTS[idx_q_raw]], ans, graph_llm_calls=24)
        self.assertEqual(tok24 - tok0, 24 * 850)

        # VRAM drops when gemma2_2b is removed
        v_full = pool_vram_gb(AGENTS)
        v_18 = pool_vram_gb([ag for ag in AGENTS if "gemma2_2b" not in ag])
        self.assertAlmostEqual(v_full - v_18, 6.0, places=2)

    def test_val_guided_prune_avoids_slow_redundant_gemma(self):
        # All backbones score identically on every val question; greedy cost-utility pruning
        # must prefer fast qwen/llama before slow gemma2_2b.
        val_f1 = [{ag: 0.8 for ag in AGENTS} for _ in range(10)]
        picked12, trace = val_guided_cost_utility_prune(val_f1, AGENTS, target_size=12, cost_exponent=0.5)
        self.assertEqual(len(picked12), 12)
        self.assertEqual(len(trace), 12)
        self.assertTrue(all("gemma2_2b" not in ag for ag in picked12))

    def test_diverse_order_and_adaptive_respect_active_mask(self):
        probs = [1.0 / 24.0] * 24
        # Give gemma2_2b the highest prob, then mask it out
        for i, ag in enumerate(AGENTS):
            if "gemma2_2b" in ag:
                probs[i] = 0.14
            else:
                probs[i] = 0.008
        mask = build_active_agent_mask(AGENTS, exclude_backbones=["gemma2_2b"])
        order = select_agents_diverse_order(AGENTS, probs, diversity_alpha=0.45, active_mask=mask)
        self.assertEqual(len(order), 18)
        self.assertTrue(all(mask[i] for i in order))

        sel_p = select_agents_adaptive_top_p(
            AGENTS, probs, top_p=0.5, k_min=1, k_max=10, diversity_alpha=0.45, active_mask=mask
        )
        self.assertTrue(1 <= len(sel_p) <= 10)
        self.assertTrue(all(mask[i] for i in sel_p))

    def test_entropy_gated_behavior(self):
        # Peaked distribution -> lower K than uniform distribution
        peaked = [0.0] * 24
        peaked[0] = 0.99
        for i in range(1, 24):
            peaked[i] = 0.01 / 23
        uniform = [1.0 / 24.0] * 24
        sel_low, h_low = select_agents_entropy_gated(AGENTS, peaked, k_min=1, k_max=10, entropy_gamma=1.0)
        sel_hi, h_hi = select_agents_entropy_gated(AGENTS, uniform, k_min=1, k_max=10, entropy_gamma=1.0)
        self.assertLess(h_low, h_hi)
        self.assertLess(len(sel_low), len(sel_hi))
        self.assertEqual(len(sel_hi), 10)

    def test_cascade_early_exit_and_escalation(self):
        probs = [0.10, 0.09, 0.08, 0.07] + [0.66 / 20] * 20
        mask = build_active_agent_mask(AGENTS, exclude_backbones=["gemma2_2b"])

        # Case 1: first two agents agree -> exits immediately at k=2
        ans_agree = {ag: "Albert Einstein" for ag in AGENTS}
        sel_easy, meta_easy = select_agents_cascade_early_exit(
            AGENTS, probs, ans_agree, k_init=2, k_max=8, agree_thresh=0.85, active_mask=mask
        )
        self.assertEqual(len(sel_easy), 2)
        self.assertTrue(meta_easy["exited_early"])
        self.assertAlmostEqual(meta_easy["agree_ratio"], 1.0, places=4)
        self.assertTrue(all(mask[i] for i in sel_easy))

        # Case 2: every agent disagrees -> escalates all the way to k_max=6
        ans_disagree = {ag: f"unique answer {i}" for i, ag in enumerate(AGENTS)}
        sel_hard, meta_hard = select_agents_cascade_early_exit(
            AGENTS, probs, ans_disagree, k_init=2, k_max=6, agree_thresh=0.95, active_mask=mask
        )
        self.assertEqual(len(sel_hard), 6)
        self.assertFalse(meta_hard["exited_early"])
        self.assertTrue(all(mask[i] for i in sel_hard))

        # Case 3: query_latency_fraction on pruned vs full
        self.assertLess(
            query_latency_fraction(
                [AGENTS[0], AGENTS[6]], AGENTS, use_strategy_mult=True
            ),
            0.15,
        )

    def test_extract_agent_names_matches_real_pyg_schema(self):
        class _MockGraph:
            def __init__(self, names):
                self.agent_names = names

            def __getitem__(self, key):
                return types.SimpleNamespace()

        g_top = _MockGraph(AGENTS[:4])
        self.assertEqual(_ra._extract_agent_names(g_top), AGENTS[:4])

        class _FallbackGraph:
            def __getitem__(self, key):
                return types.SimpleNamespace(names=AGENTS[4:8])

        self.assertEqual(_ra._extract_agent_names(_FallbackGraph()), AGENTS[4:8])

    def test_load_s1_baseline_real_files(self):
        bdir = os.path.join(ROOT, "results", "baseline_s1")
        hp = _ra._load_s1_baseline(bdir, "hotpotqa")
        self.assertIsNotNone(hp)
        self.assertEqual(hp["F1_mean"], 51.58)
        self.assertEqual(hp["F1_std"], 0.65)
        self.assertEqual(hp["EM_mean"], 39.0)
        self.assertEqual(hp["total_calls"], 48.0)

        nq = _ra._load_s1_baseline(bdir, "newsqa")
        self.assertIsNotNone(nq)
        self.assertEqual(nq["F1_mean"], 65.28)
        self.assertEqual(nq["F1_std"], 0.24)
        self.assertEqual(nq["EM_mean"], 51.47)
        self.assertEqual(nq["total_calls"], 48.0)

    def test_run_report_end_to_end(self):
        bdir = os.path.join(ROOT, "results", "baseline_s1")
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = os.path.join(tmp, "runs")
            out_dir = os.path.join(tmp, "report")
            for exp, calls, lat, f1, pool_sz, vram in [
                ("R0_kg_llm24", 48.0, 13.0, 0.54, 24, 27.3),
                ("R1_mbr_f1", 24.0, 8.5, 0.55, 24, 27.3),
                ("R2a_pool18_no_gemma", 18.0, 3.2, 0.545, 18, 21.3),
                ("R3_cost_lam0p08_beta0p0", 24.0, 8.5, 0.55, 24, 27.3),
            ]:
                for seed in ("seed_42", "seed_43"):
                    sdir = os.path.join(runs_root, "hotpotqa", exp, seed)
                    os.makedirs(sdir, exist_ok=True)
                    with open(os.path.join(sdir, "eval_only_topk1_24_results.jsonl"), "w", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "split": "test", "topk": 24, "EM": 0.40, "F1": f1,
                            "avg_k": pool_sz, "avg_latency_frac": 1.0, "avg_latency_sec": lat,
                            "avg_est_tokens": 18000.0, "avg_total_llm_calls": calls,
                            "active_pool_size": pool_sz, "pool_vram_gb": vram,
                        }) + "\n")
                    with open(os.path.join(sdir, "eval_only_adaptive_pareto.jsonl"), "w", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "split": "test", "top_p": 0.5, "EM": 0.40, "F1": f1 + 0.01,
                            "avg_k": 4.0, "avg_unique_bb": 3.0, "avg_latency_frac": 0.15,
                            "avg_latency_sec": 0.85, "avg_est_tokens": 3000.0,
                            "avg_total_llm_calls": 4.0 if exp != "R0_kg_llm24" else 28.0,
                            "active_pool_size": pool_sz, "pool_vram_gb": vram,
                        }) + "\n")
                    with open(os.path.join(sdir, "eval_only_resource_strategies.jsonl"), "w", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "split": "test", "strategy": "entropy_gated",
                            "k_min": 1, "k_max": 6, "entropy_gamma": 1.0, "cost_beta": 0.0,
                            "EM": 0.40, "F1": f1 + 0.005, "avg_k": 3.5, "avg_unique_bb": 2.5,
                            "avg_latency_frac": 0.12, "avg_latency_sec": 0.72,
                            "avg_est_tokens": 2600.0, "avg_total_llm_calls": 3.5,
                            "active_pool_size": pool_sz, "pool_vram_gb": vram,
                        }) + "\n")
                        f.write(json.dumps({
                            "split": "test", "strategy": "early_exit_cascade",
                            "k_init": 2, "k_max": 8, "agree_thresh": 0.85, "cost_beta": 0.8,
                            "EM": 0.42, "F1": f1 + 0.02, "avg_k": 2.6, "early_exit_rate": 0.75,
                            "avg_unique_bb": 2.0, "avg_latency_frac": 0.08, "avg_latency_sec": 0.45,
                            "avg_est_tokens": 1950.0, "avg_total_llm_calls": 2.6,
                            "active_pool_size": pool_sz, "pool_vram_gb": vram,
                        }) + "\n")
                    with open(os.path.join(sdir, "eval_only_cascade_predictions.jsonl"), "w", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "qid_md5": "abc", "question": "Who directed Pulp Fiction?",
                            "gold": "Quentin Tarantino", "final_pred": "Quentin Tarantino",
                            "EM": 1, "F1": 1.0, "k_used": 2, "exited_early": True,
                            "agree_ratio": 1.0, "latency_sec": 0.25, "est_tokens": 1400,
                            "selected_agents": [AGENTS[0], AGENTS[6]],
                            "selected_answers": {AGENTS[0]: "Quentin Tarantino", AGENTS[6]: "Quentin Tarantino"},
                        }) + "\n")

            args = types.SimpleNamespace(
                runs_root=runs_root, tasks="hotpotqa", baseline_dir=bdir, out_dir=out_dir,
            )
            _ra.run_report(args)

            for fn in (
                "resource_efficiency_summary.md",
                "resource_efficiency_summary.json",
                "table_resource_acl.tex",
                "resource_case_studies.md",
            ):
                p = os.path.join(out_dir, fn)
                self.assertTrue(os.path.exists(p), f"Missing {fn}")
                self.assertGreater(os.path.getsize(p), 0, f"Empty {fn}")

            with open(os.path.join(out_dir, "resource_efficiency_summary.md"), encoding="utf-8") as mf:
                md = mf.read()
            self.assertIn("Baseline S1", md)
            self.assertIn("Early-Exit Cascade", md)
            self.assertIn("51.58±0.65", md)

    def test_pareto_frontier_is_monotonic_non_dominated(self):
        pts = [
            {"avg_latency_sec": 1.0, "F1_mean": 50.0},
            {"avg_latency_sec": 1.0, "F1_mean": 55.0},
            {"avg_latency_sec": 1.5, "F1_mean": 52.0},  # dominated
            {"avg_latency_sec": 2.0, "F1_mean": 55.0},  # tie, worse x
            {"avg_latency_sec": 2.5, "F1_mean": 60.0},
            {"avg_latency_sec": 3.0, "F1_mean": 58.0},  # dominated
        ]
        front = _ra._pareto_frontier(pts, "avg_latency_sec")
        self.assertEqual(
            front,
            [
                {"avg_latency_sec": 1.0, "F1_mean": 55.0},
                {"avg_latency_sec": 2.5, "F1_mean": 60.0},
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
