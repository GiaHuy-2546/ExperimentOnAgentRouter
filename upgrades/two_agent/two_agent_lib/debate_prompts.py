# -*- coding: utf-8 -*-
"""
Unified Round-2 prompt templates for branches C, D, E, F, and G (plan_he_thong_moi §3 & §5).

Rules:
  - One single template per language across C, D, E, F, and G; only optional peer-answer and
    supporting-evidence blocks differ.
  - NEVER mention KG, knowledge graph, or TF-IDF anywhere in the prompt (blind evidence source).
  - Keep each agent's Round-1 output schema (`direct`: {"answer": "..."} vs `reason`: {"reasoning": "...", "answer": "..."}).
"""
from typing import Optional, Sequence, Tuple

from agentrouter_train.batch_prompts import MAX_ANSWER_WORDS, REASON

_SYS_DIRECT = {
    "en": (
        "You are a careful question answering agent reviewing your initial answer.\n"
        "Verify every claim strictly against the context. Keep your previous answer if it is best supported, "
        "or revise it if the context clearly supports a better short answer (at most {max_words} words, copied from the context when possible).\n"
        "If the question can be answered with yes or no, answer yes or no.\n"
        'Output ONLY one JSON object: {{"answer": "<final short answer>"}}.'
    ),
    "vi": (
        "Bạn là một tác tử hỏi đáp tiếng Việt cẩn thận đang rà soát lại đáp án ban đầu của mình.\n"
        "Hãy kiểm chứng chặt chẽ theo ngữ cảnh. Giữ nguyên đáp án trước đó nếu nó có căn cứ tốt nhất, "
        "hoặc sửa lại nếu ngữ cảnh ủng hộ rõ ràng một đáp án ngắn gọn khác (tối đa {max_words} từ, trích từ ngữ cảnh khi có thể).\n"
        "Quy tắc BẮT BUỘC:\n"
        '1. "answer" là đáp án ngắn gọn của câu hỏi. KHÔNG dùng "answer" để nhận xét đúng/sai cho đáp án khác.\n'
        '2. Nếu là câu hỏi đúng/sai, chỉ trả lời đúng một từ: "đúng" hoặc "không".\n'
        "3. KHÔNG để trống \"answer\", KHÔNG trả lời 'No answer' hay 'không rõ'.\n"
        'Chỉ trả về DUY NHẤT một đối tượng JSON: {{"answer": "<đáp án cuối cùng>"}}.'
    ),
}

_SYS_REASON = {
    "en": (
        "You are a careful question answering agent reviewing your initial answer.\n"
        "Verify every claim strictly against the context. First briefly explain in at most 60 words whether you keep or revise "
        "your previous answer and why. Then give the final answer in as few words as possible (at most {max_words} words, copied from the context when possible). "
        "If the question can be answered with yes or no, answer yes or no.\n"
        'Output ONLY one JSON object with two keys, in this order: "reasoning" and "answer".'
    ),
    "vi": (
        "Bạn là một tác tử hỏi đáp tiếng Việt cẩn thận đang rà soát lại đáp án ban đầu của mình.\n"
        "Hãy kiểm chứng chặt chẽ theo ngữ cảnh, sau đó quyết định giữ nguyên hay sửa lại đáp án trước đó.\n"
        "Chỉ trả về DUY NHẤT một đối tượng JSON có hai khóa, theo đúng thứ tự:\n"
        '{{"reasoning": "<lý do giữ hoặc sửa, tối đa 60 từ>", "answer": "<đáp án cuối cùng, tối đa {max_words} từ>"}}\n'
        "Quy tắc BẮT BUỘC:\n"
        '1. "answer" là đáp án của câu hỏi (cụm từ ngắn gọn trích từ ngữ cảnh). KHÔNG dùng "answer" để nhận xét phần suy luận đúng hay sai.\n'
        '2. Nếu là câu hỏi đúng/sai, chỉ trả lời đúng một từ: "đúng" hoặc "không".\n'
        "3. KHÔNG để trống \"answer\", KHÔNG trả lời 'No answer' hay 'không rõ'."
    ),
}


def _format_evidence_block(
    lang: str,
    self_evidence: Optional[Sequence[str]],
    peer_evidence: Optional[Sequence[str]],
    has_peer: bool,
) -> str:
    """Neutral evidence block with zero mention of evidence source (no KG / TF-IDF keywords)."""
    lines = []
    if self_evidence:
        label = "Relevant sentences for your previous answer:" if lang == "en" else "Các câu trích liên quan đến đáp án trước đó của bạn:"
        lines.append(label)
        for s in self_evidence:
            lines.append(f"- {s}")
    if has_peer and peer_evidence:
        label = "Relevant sentences for the other agent's answer:" if lang == "en" else "Các câu trích liên quan đến đáp án của tác tử khác:"
        lines.append(label)
        for s in peer_evidence:
            lines.append(f"- {s}")
    if not lines:
        return ""
    header = "SUPPORTING CONTEXT SENTENCES:" if lang == "en" else "CÁC CÂU TRÍCH TỪ NGỮ CẢNH:"
    return header + "\n" + "\n".join(lines)


def round2_messages(
    lang: str,
    kind: str,
    question: str,
    context: str,
    self_ans: str,
    peer_ans: Optional[str] = None,
    self_evidence: Optional[Sequence[str]] = None,
    peer_evidence: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """Build `(system, user)` messages for Round-2 review/exchange."""
    if lang not in ("en", "vi"):
        raise ValueError(f"Unsupported lang: {lang}")
    if kind not in ("direct", REASON):
        raise ValueError(f"Unsupported kind: {kind}")

    max_words = MAX_ANSWER_WORDS[lang]
    system = (_SYS_REASON[lang] if kind == REASON else _SYS_DIRECT[lang]).format(max_words=max_words)

    has_peer = peer_ans is not None
    ev_block = _format_evidence_block(lang, self_evidence, peer_evidence, has_peer=has_peer)

    if lang == "en":
        parts = [
            f"CONTEXT:\n{context}",
            f"QUESTION:\n{question}",
            f"Your previous answer: {self_ans}",
        ]
        if has_peer:
            parts.append(f"Another agent's answer: {peer_ans}")
        if ev_block:
            parts.append(ev_block)
        parts.append("Review the context carefully, keep or revise your answer, and return ONLY the JSON object.")
    else:
        parts = [
            f"NGỮ CẢNH:\n{context}",
            f"CÂU HỎI:\n{question}",
            f"Đáp án trước đó của bạn: {self_ans}",
        ]
        if has_peer:
            parts.append(f"Đáp án của tác tử khác: {peer_ans}")
        if ev_block:
            parts.append(ev_block)
        parts.append("Hãy kiểm tra kỹ ngữ cảnh, giữ nguyên hoặc sửa đáp án, rồi chỉ trả về đối tượng JSON.")

    return system, "\n\n".join(parts)
