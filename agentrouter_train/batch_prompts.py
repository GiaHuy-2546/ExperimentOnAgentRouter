# -*- coding: utf-8 -*-
"""
Prompts and answer parsing for the offline batch runner (`scripts/llm_worker.py`).

Request kinds:
  - direct : the project's own QA prompt (`OpenAILLM._build_qa_prompts`), unchanged
  - reason : one extra setting that writes its reasoning down before the answer
  - links  : the original 24-call agent->entity selection used to build the original graph
  - qtype  : the original question-type classification for NewsQA

Every JSON reply is started for the model (`{"answer": "`) and stopped at the closing quote, so it is valid JSON
without a grammar engine. On 360 calls this gave the same answer as guided decoding 89% of the time, with equal F1.
"""
import json
import re
from typing import Dict, List, Tuple

from .llm import OpenAILLM
from .routing_utils import INVALID_VOTE_ANSWERS
from .text_utils import canon_for_match, normalize_space

# Every model runs in the same engine, so their times can be compared. `engine` holds what a 16 GB T4 can take.
LLMS: Dict[str, Dict[str, object]] = {
    "qwen2p5_3b": {"hf": "Qwen/Qwen2.5-3B-Instruct", "engine": {"read_budget": 32000}},
    "llama3p2_3b": {"hf": "unsloth/Llama-3.2-3B-Instruct", "engine": {"read_budget": 32000}},
    "phi3p5_mini": {"hf": "microsoft/Phi-3.5-mini-instruct", "engine": {"read_budget": 12000}},
    # Gemma 2 caps its attention scores, which only the "eager" attention does, and overflows in plain float16.
    "gemma2_2b": {"hf": "unsloth/gemma-2-2b-it", "engine": {"read_budget": 12000, "attn": "eager", "wide_residual": True}},
    "vylinh_3b": {"hf": "arcee-ai/Arcee-VyLinh", "engine": {"read_budget": 32000}},
}
BASE_LLMS = ("qwen2p5_3b", "llama3p2_3b", "phi3p5_mini", "gemma2_2b")
SETTINGS = ("raw", "cot", "sc", "mad", "react_reflect", "summary")
REASON = "reason"

MAX_ANSWER_WORDS = {"en": 20, "vi": 25}
_ANSWER_STOPS = ['"}', '"\n', '" }', '",']

KIND_CFG: Dict[str, Dict[str, object]] = {
    "direct": {"prefix": '{"answer": "', "stop": _ANSWER_STOPS, "max_tokens": {"en": 64, "vi": 80}, "temperature": 0.3},
    "reason": {"prefix": '{"reasoning": "', "stop": ['"}', '"\n}', '" }'], "max_tokens": {"en": 220, "vi": 260}, "temperature": 0.3},
    "links": {"prefix": '{"entities": ["', "stop": ["]"], "max_tokens": {"en": 300, "vi": 300}, "temperature": 0.0},
    "qtype": {"prefix": "", "stop": None, "max_tokens": {"en": 16, "vi": 16}, "temperature": 0.0},
}

_REASON_SYSTEM = {
    "en": (
        "You are a careful question answering agent. Read the context, find the facts you need, connect them, then answer.\n"
        "First write your reasoning in at most 60 words. Then give the final answer in as few words as possible, "
        "copied exactly from the context. If the question can be answered with yes or no, answer yes or no.\n"
        'Output ONLY one JSON object with two keys, in this order: "reasoning" and "answer".'
    ),
    # The rules are those of the direct Vietnamese prompt. Without the template and rule 1, some models wrote a correct
    # reasoning and then used "answer" to judge it ("đúng"): Gemma did so on 282 of 700 ViQuAD questions.
    "vi": (
        "Bạn là một tác tử hỏi đáp tiếng Việt cẩn thận. Hãy đọc ngữ cảnh, tìm các dữ kiện cần thiết, nối chúng lại rồi mới trả lời.\n"
        "Chỉ trả về DUY NHẤT một đối tượng JSON có hai khóa, theo đúng thứ tự:\n"
        '{"reasoning": "<suy luận, tối đa 60 từ>", "answer": "<đáp án ngắn gọn của câu hỏi>"}\n'
        "Quy tắc BẮT BUỘC:\n"
        '1. "answer" là đáp án của câu hỏi: thực thể hoặc cụm từ ngắn gọn chính xác nhất trích từ ngữ cảnh (tối đa 25 từ). '
        'KHÔNG dùng "answer" để nhận xét phần suy luận đúng hay sai.\n'
        "2. Nếu câu hỏi là câu hỏi đúng/sai (ví dụ: '... phải không?', 'Có phải ... không?'), chỉ trả lời đúng một từ: \"đúng\" hoặc \"không\".\n"
        "3. KHÔNG để trống \"answer\", KHÔNG trả lời 'No answer' hay 'không rõ'."
    ),
}
_REASON_USER = {
    "en": "CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nReturn ONLY the JSON object.",
    "vi": "NGỮ CẢNH:\n{context}\n\nCÂU HỎI:\n{question}\n\nChỉ trả về đối tượng JSON.",
}


def agent_id(llm: str, setting: str) -> str:
    return f"BACKBONE::{llm}::AGENT::{setting}"


def direct_messages(lang: str, role: str, prompt: str, question: str, context: str) -> Tuple[str, str]:
    """(system, user) text of the project's QA prompt. Only the text is needed, so no API client is created."""
    builder = OpenAILLM.__new__(OpenAILLM)
    builder.lang = lang
    return builder._build_qa_prompts(role, prompt, question, context, MAX_ANSWER_WORDS[lang], is_async=True)


def reason_messages(lang: str, question: str, context: str) -> Tuple[str, str]:
    return _REASON_SYSTEM[lang], _REASON_USER[lang].format(context=context, question=question)


def to_chat(hf_id: str, system: str, user: str) -> List[Dict[str, str]]:
    return OpenAILLM._build_messages(hf_id, system, user)


def finish_reply(kind: str, text: str, stop_reason) -> str:
    """Put back the opening we wrote for the model and the closing removed by the stop string."""
    prefix = str(KIND_CFG[kind]["prefix"])
    if kind == "qtype":
        return text
    if kind == "links":
        return prefix + text + ("]}" if stop_reason else "")
    if stop_reason in ('"}', '"\n}', '" }', '"\n'):
        return prefix + text + '"}'
    return prefix + text


def parse_answer(reply: str, lang: str) -> str:
    """Same cleaning as `OpenAILLM._force_plain_json`: short plain text, or 'No answer'."""
    answer = None
    start = reply.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(reply[start:])
            if isinstance(obj, dict) and "answer" in obj:
                answer = str(obj["answer"])
        except ValueError:
            pass
    if answer is None:
        m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', reply, re.S)
        answer = m.group(1).replace('\\"', '"') if m else ""
    answer = normalize_space(answer).strip().strip('"').strip("'").strip()
    answer = OpenAILLM._limit_words(answer, MAX_ANSWER_WORDS[lang])
    return answer or "No answer"


def parse_reasoning(reply: str) -> str:
    m = re.search(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)', reply, re.S)
    return normalize_space(m.group(1)) if m else ""


# --------------------------------------------------------------------------------------------------
# Vietnamese yes/no: the prompt asks for "đúng" / "không", but some models reply "có" / "sai".
# --------------------------------------------------------------------------------------------------
_VI_YES_NO_QUESTION = re.compile(
    r"phải không|có phải|đúng không|hay không|có cùng|đúng hay sai|\bcùng\b.*\bkhông\b|\b(?:không|chưa)\s*\??\s*$", re.I
)
_VI_YES = {"có", "phải", "đúng", "đúng vậy", "đúng rồi", "chính xác", "vâng", "có phải", "yes", "true"}
_VI_NO = {"không", "sai", "không phải", "không đúng", "chưa", "no", "false"}


def is_vi_yes_no_question(question: str) -> bool:
    """Decided from the wording of the question only, never from the gold answer."""
    return bool(_VI_YES_NO_QUESTION.search(normalize_space(question).lower()))


def normalize_vi_yes_no(answer: str, question: str) -> str:
    """Map a yes/no reply to the label used by the dataset. Answers to other questions are returned as they are."""
    if not is_vi_yes_no_question(question):
        return answer
    key = canon_for_match(answer)
    if key in INVALID_VOTE_ANSWERS:
        return answer
    if key in _VI_YES or key.startswith(("đúng ", "có ")):
        return "đúng"
    if key in _VI_NO or key.startswith(("không ", "sai ")):
        return "không"
    return answer
