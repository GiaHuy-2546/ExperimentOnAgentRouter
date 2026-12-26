# -*- coding: utf-8 -*-
"""
Single source of truth for the LM01 v4 two-agent exchange contract (Mới 1 & Mới 2).

All locked agent pairs, Branch B extra LLMs, Branch G single agents, view mappings,
and answer agreement/normalization rules live here so runner, worker, and evaluator
can never drift apart.
"""
from typing import Dict, Tuple

from agentrouter_train.batch_prompts import REASON, normalize_vi_yes_no
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS
from agentrouter_train.text_utils import canon_for_match

AgentPair = Tuple[Tuple[str, str], Tuple[str, str]]

ORDER: Tuple[str, ...] = ("hotpotqa", "vimqa", "newsqa", "viquad")
MAIN_TASKS: Tuple[str, ...] = ("hotpotqa", "vimqa")
AUX_TASKS: Tuple[str, ...] = ("newsqa", "viquad")

VIEW: Dict[str, str] = {
    "hotpotqa": "graph",
    "vimqa": "graph",
    "newsqa": "full",
    "viquad": "cut",
}

LANG: Dict[str, str] = {
    "hotpotqa": "en",
    "vimqa": "vi",
    "newsqa": "en",
    "viquad": "vi",
}

# Primary locked agent pairs selected on the validation (current) set — Plan §3.
LOCKED_PAIRS: Dict[str, AgentPair] = {
    "hotpotqa": (("qwen2p5_3b", REASON), ("llama3p2_3b", REASON)),
    "vimqa": (("qwen2p5_3b", REASON), ("gemma2_2b", "raw")),
    "newsqa": (("llama3p2_3b", REASON), ("phi3p5_mini", "raw")),
    "viquad": (("qwen2p5_3b", "raw"), ("llama3p2_3b", "raw")),
}

# Secondary pair for HotpotQA sensitivity check — Plan Decision 11.
PAIR2: Dict[str, AgentPair] = {
    "hotpotqa": (("qwen2p5_3b", REASON), ("phi3p5_mini", REASON)),
}

# Branch B: two extra LLMs asked when the locked pair disagrees (same max 4 calls).
EXTRA_LLMS: Dict[str, AgentPair] = {
    "hotpotqa": (("phi3p5_mini", REASON), ("gemma2_2b", REASON)),
    "vimqa": (("llama3p2_3b", "raw"), ("phi3p5_mini", REASON)),
    "newsqa": (("qwen2p5_3b", "raw"), ("gemma2_2b", REASON)),
    "viquad": (("gemma2_2b", "raw"), ("phi3p5_mini", "raw")),
}

# Branch G: single strongest agent revising its own answer with KG evidence (2 calls).
SINGLE_G_AGENT: Dict[str, Tuple[str, str]] = {
    "hotpotqa": ("phi3p5_mini", REASON),
    "vimqa": ("qwen2p5_3b", REASON),
    "newsqa": ("qwen2p5_3b", "raw"),
    "viquad": ("llama3p2_3b", "raw"),
}

# Round-2 experiment branches executed on GPU.
EXCHANGE_BRANCHES: Tuple[str, ...] = ("C", "D", "E", "F")
PAIR2_BRANCHES: Tuple[str, ...] = ("C", "D", "E")

YES_NO_CANON = frozenset({"yes", "no", "đúng", "không"})
OVERLAP_STOP_THRESHOLD = 0.70
BAD_FORMAT_THRESHOLD = 0.05
ROUND2_TEMPERATURE = 0.0
EVIDENCE_TOP_K = 2


def kind_of_setting(setting: str) -> str:
    return REASON if setting == REASON else "direct"


def clean_answer(ans: str, task: str, question: str) -> str:
    text = str(ans or "")
    return normalize_vi_yes_no(text, question) if task == "vimqa" else text


def is_valid_answer(ans: str, task: str, question: str) -> bool:
    key = canon_for_match(clean_answer(ans, task, question))
    return bool(key) and key not in INVALID_VOTE_ANSWERS


def is_yes_no_answer(ans: str, task: str, question: str) -> bool:
    key = canon_for_match(clean_answer(ans, task, question))
    return key in YES_NO_CANON


def answers_agree(ans1: str, ans2: str, task: str, question: str) -> bool:
    """Compare two answers under the contract: empty/invalid answers always count as disagreement."""
    if not is_valid_answer(ans1, task, question) or not is_valid_answer(ans2, task, question):
        return False
    k1 = canon_for_match(clean_answer(ans1, task, question))
    k2 = canon_for_match(clean_answer(ans2, task, question))
    return k1 == k2


def pair_label(pair: AgentPair) -> str:
    return f"{pair[0][0]}/{pair[0][1]} + {pair[1][0]}/{pair[1][1]}"
