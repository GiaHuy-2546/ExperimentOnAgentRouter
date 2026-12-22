# -*- coding: utf-8 -*-
from .llm import OpenAILLM
from .text_utils import normalize_space, canon_for_match, exact_match, f1_score
from .io_utils import load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks
from .model import RouterGNN, QueryMLPRouter, BipartiteGraphRouter, build_router_model
from .routing_utils import (
    INVALID_VOTE_ANSWERS,
    DEFAULT_BACKBONE_LATENCY_MIN,
    DEFAULT_AGENT_CALL_SEC,
    DEFAULT_STRATEGY_COST_MULT,
    DEFAULT_GRAPH_LLM24_SEC,
    DEFAULT_GRAPH_ZEROLLM_SEC,
    DEFAULT_BACKBONE_VRAM_GB,
    parse_backbone_role,
    parse_backbone_costs,
    parse_strategy_costs,
    agent_call_latency_sec,
    normalized_agent_cost_vector,
    query_latency_fraction,
    query_latency_sec,
    estimate_query_tokens,
    pool_vram_gb,
    build_active_agent_mask,
    val_guided_cost_utility_prune,
    aggregate_answers_exact,
    aggregate_answers_mbr,
    select_agents_diverse_order,
    select_agents_adaptive_top_p,
    select_agents_entropy_gated,
    select_agents_cascade_early_exit,
)
