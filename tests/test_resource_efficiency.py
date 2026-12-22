# -*- coding: utf-8 -*-
"""Pure-Python unit tests for resource-efficiency utilities (no torch/numpy required)."""
import importlib.util
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def _load_routing_utils_standalone():
    """Load text_utils + routing_utils without triggering __init__.py (avoids torch/regex on pure Python)."""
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
    return sys.modules[f"{pkg_name}.routing_utils"]


_ru = _load_routing_utils_standalone()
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
