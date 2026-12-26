# -*- coding: utf-8 -*-
"""Lazy package exports so CPU-only submodules work without torch_geometric installed."""
import importlib

_EXPORTS = {
    "OpenAILLM": (".llm", "OpenAILLM"),
    "normalize_space": (".text_utils", "normalize_space"),
    "canon_for_match": (".text_utils", "canon_for_match"),
    "exact_match": (".text_utils", "exact_match"),
    "f1_score": (".text_utils", "f1_score"),
    "load_pyg": (".io_utils", "load_pyg"),
    "find_json_by_question": (".io_utils", "find_json_by_question"),
    "read_json": (".io_utils", "read_json"),
    "truncate": (".io_utils", "truncate"),
    "subgraph_blocks": (".io_utils", "subgraph_blocks"),
    "RouterGNN": (".model", "RouterGNN"),
    "QueryMLPRouter": (".model", "QueryMLPRouter"),
    "BipartiteGraphRouter": (".model", "BipartiteGraphRouter"),
    "build_router_model": (".model", "build_router_model"),
    "INVALID_VOTE_ANSWERS": (".routing_utils", "INVALID_VOTE_ANSWERS"),
    "DEFAULT_BACKBONE_LATENCY_MIN": (".routing_utils", "DEFAULT_BACKBONE_LATENCY_MIN"),
    "parse_backbone_role": (".routing_utils", "parse_backbone_role"),
    "parse_backbone_costs": (".routing_utils", "parse_backbone_costs"),
    "normalized_agent_cost_vector": (".routing_utils", "normalized_agent_cost_vector"),
    "query_latency_fraction": (".routing_utils", "query_latency_fraction"),
    "aggregate_answers_exact": (".routing_utils", "aggregate_answers_exact"),
    "aggregate_answers_mbr": (".routing_utils", "aggregate_answers_mbr"),
    "select_agents_diverse_order": (".routing_utils", "select_agents_diverse_order"),
    "select_agents_adaptive_top_p": (".routing_utils", "select_agents_adaptive_top_p"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = _EXPORTS[name]
    val = getattr(importlib.import_module(mod_name, __name__), attr)
    globals()[name] = val
    return val
