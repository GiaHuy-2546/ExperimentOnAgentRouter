# -*- coding: utf-8 -*-
import os, json, yaml, time, threading
import regex as re
from typing import List, Dict, Any, Optional, Tuple, Set
from openai import OpenAI

# =========================
# Backbones × Strategies → 24 agents (OpenAI / OpenAI-compatible vLLM)
# =========================
BACKBONES: List[Dict[str, Any]] = [
    {
        "bb_id": "BACKBONE::qwen2p5_3b",
        "provider": "openai",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "ctx": 32000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Qwen 2.5 3B instruction-tuned (RoPE, SwiGLU, RMSNorm)\n"
            "- Priorities: coverage-first then deduplicate; strong structured JSON adherence\n"
            "- Style: crisp structured outputs; emphasize relation-linked tags\n"
            "- Risk control: prefer candidates that appear in both question-hits and relation hubs"
        )
    },
    {
        "bb_id": "BACKBONE::llama3p2_3b",
        "provider": "openai",
        "model": "meta-llama/Llama-3.2-3B-Instruct",
        "ctx": 128000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Llama 3.2 family, 3B instruction-tuned\n"
            "- Priorities: strict instruction following; stable low-latency selection\n"
            "- Style: exact schema output; prioritize entities explicitly mentioned in the question\n"
            "- Risk control: zero hallucinations; drop any candidate not in the provided list"
        )
    },
    {
        "bb_id": "BACKBONE::gemma2_2b",
        "provider": "openai",
        "model": "google/gemma-2-2b-it",
        "ctx": 8192,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Gemma 2 2B instruction-tuned (sliding window + global attention)\n"
            "- Priorities: concise multi-hop recall; pick minimal bridge entities\n"
            "- Style: schema-faithful, avoid redundancy; high precision on question-linked nodes\n"
            "- Risk control: resist OOD names; prefer edges with clear relation support"
        )
    },
    {
        "bb_id": "BACKBONE::phi3p5_mini",
        "provider": "openai",
        "model": "microsoft/Phi-3.5-mini-instruct",
        "ctx": 128000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Phi-3.5-mini 3.8B reasoning-optimized instruction model\n"
            "- Priorities: deep, concise logical planning distilled to final entity list\n"
            "- Style: structured, verifiable selection; prefer entities with strongest direct support\n"
            "- Risk control: aggressively reject invented names; if tie, choose more general bridge"
        )
    },
]

STRATEGY_TEMPLATES: List[Dict[str, Any]] = [
    {"sid": "raw",           "role": "retriever",        "top_k": 30, "prompt":
     "You are a retrieval-focused QA agent.\nTask: Given a question, context, and a list of entity candidates with "
     "typed relations, select a minimal set of entities that directly support answering the question.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations; no outside knowledge.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Prefer entities explicitly mentioned in the question and strongly connected to likely answers.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "cot",           "role": "reasoner",         "top_k": 40, "prompt":
     "You are a multi-hop reasoning expert agent.\nTask: Using the question, entity candidates, and relations, "
     "silently think step-by-step about possible multi-hop chains, then select the needed entities.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations.\n"
     "• Select entities that serve as BRIDGES between question and answer.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "sc",            "role": "self_consistency", "top_k": 35, "prompt":
     "You are a self-consistency agent.\nTask: Independently sample multiple plausible entity selections for the given "
     "question and context, then internally perform majority voting to decide the final set.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations.\n"
     "• Generate diverse candidate sets internally, then pick the majority-agreed entities.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "mad",           "role": "debate",           "top_k": 30, "prompt":
     "You are a debate-style agent that internally simulates two debaters and one judge.\n"
     "Process (INTERNAL, DO NOT SHOW):\n• Debater A proposes an entity set with evidence.\n"
     "• Debater B critiques or offers alternatives。\n• The Judge merges and trims to the final set.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure the final set is well-supported and concise。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "react_reflect", "role": "self_critique",    "top_k": 25, "prompt":
     "You are a reasoning agent with self-critique。\nProcess (INTERNAL, DO NOT SHOW):\n"
     "• Draft an entity selection plan (ReAct)。\n• Then act as a critic to check for errors or omissions。\n"
     "• Revise if needed and finalize the entity set。\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure coverage and remove redundancies。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "summary",       "role": "summarizer",       "top_k": 20, "prompt":
     "You are a summarizing selector that internally simulates two independent agents (A and B), then merges outputs。\n"
     "Process (INTERNAL, DO NOT SHOW):\n• Agent A selects entities。\n• Agent B selects entities independently。\n"
     "• Summarizer compares A and B and chooses the better set。\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure concise, well-justified final set。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
]

def expand_agents(backbones: List[Dict[str, Any]] = BACKBONES,
                  strategies: List[Dict[str, Any]] = STRATEGY_TEMPLATES) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for bb in backbones:
        for st in strategies:
            out.append({
                "id": f"{bb['bb_id']}::AGENT::{st['sid']}",
                "role": st["role"],
                "top_k": st["top_k"],
                "prompt": st["prompt"],
                "backbone_id": bb["bb_id"],
                "provider": bb["provider"],
                "model": bb["model"],
                "ctx": bb.get("ctx", 8192),
                "strategy": st["sid"],
                "backbone_desc": bb.get("desc", "")
            })
    return out

# =========================
# Config I/O
# =========================
def _validate_agents(data: Any) -> List[Dict[str, Any]]:
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError("agents config must be a list of dicts")
    for x in data:
        if "id" not in x or "role" not in x:
            raise ValueError("Each agent must include at least 'id' and 'role'")
        x.setdefault("prompt", ""); x.setdefault("top_k", 20)
    return data

def _safe_load_config(cfg_path: str) -> List[Dict[str, Any]]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return _validate_agents(yaml.safe_load(f) if cfg_path.endswith((".yaml",".yml")) else json.load(f))

def load_agents(cfg_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if cfg_path and os.path.isfile(cfg_path):
        try:
            agents = _safe_load_config(cfg_path)
            print(f"[OK] Loaded {len(agents)} agents from {cfg_path}")
            return agents
        except Exception as e:
            print(f"[Warn] Failed to load agents from {cfg_path}: {e}. Falling back to expanded defaults.")
    agents = expand_agents(BACKBONES, STRATEGY_TEMPLATES)
    print(f"[OK] Using expanded default agents: {len(agents)}")
    return agents

# =========================
# Utils
# =========================
def _truncate(text: str, max_chars: int) -> str:
    if not text or len(text) <= max_chars: return text
    half = max_chars // 2
    return text[:half] + "\n...\n" + text[-half:]

def _try_extract_json_block(text: str) -> Optional[str]:
    if not text:
        return None
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    m = re.search(r"\{(?:[^{}]|(?R))*\}", s)
    return m.group(0) if m else None

def _normalize_llm_output(raw: str, candidates: List[str], k: int) -> List[str]:
    candset = set(candidates)
    try:
        data = json.loads(raw or "{}")
    except Exception:
        raw_json = _try_extract_json_block(raw or "")
        if not raw_json:
            return []
        try:
            data = json.loads(raw_json)
        except Exception:
            return []
    sel = data.get("entities", [])
    if not isinstance(sel, list):
        return []
    out, seen = [], set()
    for name in sel:
        if isinstance(name, str):
            n = name.strip()
            if n in candset and n not in seen:
                out.append(n); seen.add(n)
                if len(out) >= k:
                    break
    return out

# =========================
# OpenAI LLM Connector (synchronous version)
#  - Synchronous client OpenAI()
#  - Local TPM/RPM token bucket (synchronous)
# =========================

# ---- Local rate and token estimation (synchronous) ----
_OPENAI_TPM_LIMIT = int(os.environ.get("OPENAI_TPM_LIMIT", "200000"))  # tokens per minute
_OPENAI_RPM_LIMIT = int(os.environ.get("OPENAI_RPM_LIMIT", "3000"))    # requests per minute

_tokens_used_this_minute = 0
_requests_used_this_minute = 0
_window_start_ts = time.time()
_rate_lock = threading.Lock()

def _reset_rate_window_if_needed() -> None:
    global _tokens_used_this_minute, _requests_used_this_minute, _window_start_ts
    now = time.time()
    if now - _window_start_ts >= 60.0:
        _tokens_used_this_minute = 0
        _requests_used_this_minute = 0
        _window_start_ts = now

def _estimate_tokens(messages: List[Dict[str, str]], max_tokens: int) -> int:
    total_chars = 0
    for m in messages:
        c = m.get("content") or ""
        total_chars += len(c)
    prompt_tokens = (total_chars // 4) + 10 * len(messages) + 20
    return prompt_tokens + int(max_tokens)

def _throttle_until_available(messages: List[Dict[str, str]], max_tokens: int) -> None:
    global _tokens_used_this_minute, _requests_used_this_minute
    if _OPENAI_TPM_LIMIT <= 0 and _OPENAI_RPM_LIMIT <= 0:
        return
    required = _estimate_tokens(messages, max_tokens)
    while True:
        with _rate_lock:
            _reset_rate_window_if_needed()
            tpm_ok = (_OPENAI_TPM_LIMIT <= 0) or (_tokens_used_this_minute + required <= _OPENAI_TPM_LIMIT)
            rpm_ok = (_OPENAI_RPM_LIMIT <= 0) or (_requests_used_this_minute + 1 <= _OPENAI_RPM_LIMIT)
            if tpm_ok and rpm_ok:
                _tokens_used_this_minute += required
                _requests_used_this_minute += 1
                return
        time.sleep(0.05)

# Global client pool (supports multi-replica DP=2 via OPENAI_BASE_URLS="url1,url2")
def _init_clients() -> List[OpenAI]:
    urls_raw = os.environ.get("OPENAI_BASE_URLS", "").strip()
    urls = [u.strip() for u in urls_raw.split(",") if u.strip()] if urls_raw else []
    if not urls:
        single = os.environ.get("OPENAI_BASE_URL", "").strip()
        if single:
            urls = [single]
    api_key = os.environ.get("OPENAI_API_KEY", "").strip() or ("EMPTY" if urls else "")
    if urls:
        return [OpenAI(base_url=u, api_key=api_key, timeout=120.0) for u in urls]
    if api_key:
        return [OpenAI(api_key=api_key, timeout=120.0)]
    return []

_CLIENTS: List[OpenAI] = _init_clients()
_CLIENT_SINGLETON: Optional[OpenAI] = _CLIENTS[0] if _CLIENTS else None
_rr_counter = 0
_rr_lock = threading.Lock()

def _pick_client(replica_idx: Optional[int] = None) -> Optional[OpenAI]:
    global _rr_counter
    if not _CLIENTS:
        return None
    if len(_CLIENTS) == 1:
        return _CLIENTS[0]
    if replica_idx is not None:
        return _CLIENTS[int(replica_idx) % len(_CLIENTS)]
    with _rr_lock:
        c = _CLIENTS[_rr_counter % len(_CLIENTS)]
        _rr_counter += 1
        return c

def link_messages(
    agent: Dict[str, Any],
    question: str,
    context: str,
    entity_names: List[str],
    entity_meta: Dict[str, Dict[str, Any]],
    rel_triples: Optional[List[Tuple[str, str, str]]],
    k: int,
    call_model: str,
    lang: str = "en",
) -> List[Dict[str, str]]:
    """The agent->entity request, shared by the live client below and by the offline batch in `scripts/llm_worker.py`."""
    ent_block = "\n".join(
        f"- {n} :: type={entity_meta.get(n, {}).get('type','?')}, "
        f"mentions={int(entity_meta.get(n, {}).get('mentions',0))}, "
        f"is_qhit={int(entity_meta.get(n, {}).get('is_qhit',0))}, "
        f"is_support={int(entity_meta.get(n, {}).get('is_support',0))}"
        for n in entity_names
    )[:5000]
    rel_block = "" if not rel_triples else "\n".join(
        f"{s} --{r}--> {t}" for (s, r, t) in rel_triples[:60]
    )[:1500]

    backbone_desc = agent.get("backbone_desc", "")
    if lang == "vi":
        # The English request below, rule by rule. The behaviour profile of the backbone stays as it is.
        sys = (
            "NHIỆM VỤ:\n"
            "- Đọc câu hỏi và ngữ cảnh để tìm các thực thể là manh mối và điểm nối giúp giải bài toán.\n"
            "- Ưu tiên thực thể cầu nối giúp đi từ câu hỏi tới đáp án, không chỉ chọn đáp án cuối cùng.\n"
            "- Nếu thực thể đáp án có trong danh sách ứng viên thì chọn cả nó, cùng với các thực thể manh mối.\n"
            "Bạn PHẢI nhập vai đúng theo Hồ sơ hành vi được cho khi lựa chọn.\n"
            "KHÔNG viết suy luận, KHÔNG giải thích, KHÔNG markdown, KHÔNG code.\n"
            "Chỉ trả về JSON.\n"
            "\n"
            "QUY ĐỊNH ĐẦU RA:\n"
            "- Một đối tượng JSON duy nhất đúng theo schema: "
            '{"type":"object","required":["entities"],"properties":{"entities":{"type":"array","items":{"type":"string"},"minItems":1}}}\n'
            "- Không thêm khóa khác. Không viết gì sau JSON.\n"
            "- Mỗi phần tử PHẢI là một tên trong danh sách ứng viên (CHÉP ĐÚNG NGUYÊN VĂN, giữ dấu tiếng Việt).\n"
            "- Số lượng: 1..TOP_K. Nếu nhiều hơn TOP_K tên phù hợp, giữ TOP_K tên tốt nhất.\n"
            "- Tên không có trong danh sách thì BỎ (KHÔNG đổi tên). Phải còn ít nhất một phần tử.\n"
        )
        usr = (
            f"CÂU HỎI:\n{question}\n\n"
            f"NGỮ CẢNH (đã rút gọn):\n{_truncate(context, 4000)}\n\n"
            f"THỰC THỂ ỨNG VIÊN (dùng ĐÚNG tên):\n{ent_block}\n\n"
            f"QUAN HỆ (nếu có):\n{rel_block}\n\n"
            f"=== Hồ sơ hành vi (hãy làm theo) ===\n{backbone_desc}\n\n"
            f"AGENT_ROLE: {agent.get('role')}\nAGENT_STRATEGY: {agent.get('strategy')}\nTOP_K: {k}\n\n"
            'Chỉ trả về:\n{"entities": ["<tên ứng viên chính xác>", "..."]}'
        )
        if "gemma" in call_model.lower():
            return [{"role": "user", "content": f"{sys}\n\n{usr}"}]
        return [{"role": "system", "content": sys}, {"role": "user", "content": usr}]
    sys = (
        "TASK CLARIFICATION:\n"
        "- Read the question and context to identify entities that act as clues and connectors for solving the problem.\n"
        "- Prefer bridge/stepping-stone entities that help link the question to answers, not only final answers.\n"
        "- If answer entities are among candidates, include them as well, alongside the supporting clue entities.\n"
        "You MUST ROLEPLAY the specified Backbone Behavioral Contract exactly to make selections.\n"
        "NO chain-of-thought, NO explanations, NO markdown, NO code fences.\n"
        "Return JSON ONLY.\n"
        "\n"
        "STRICT OUTPUT CONTRACT v2:\n"
        "- Output a single JSON object exactly matching the schema: "
        '{"type":"object","required":["entities"],"properties":{"entities":{"type":"array","items":{"type":"string"},"minItems":1}}}\n'
        "- Key order does not matter. No extra keys. No trailing text.\n"
        "- Each item MUST be one of the provided candidate names (EXACT MATCH).\n"
        "- Length: 1..TOP_K. If more than TOP_K are valid, keep the best TOP_K and drop the rest.\n"
        "- If a chosen name is not in candidates, DROP it (do NOT rename). Ensure at least one item remains.\n"
    )

    # Put shared per-sample content FIRST to maximize vLLM Automatic Prefix Caching across all 24 agents
    usr = (
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT (truncated):\n{_truncate(context, 4000)}\n\n"
        f"ENTITY_CANDIDATES (use EXACT names):\n{ent_block}\n\n"
        f"TYPED_RELATIONS (optional):\n{rel_block}\n\n"
        f"=== Backbone Behavioral Contract (emulate this behavior) ===\n{backbone_desc}\n\n"
        f"AGENT_ROLE: {agent.get('role')}\nAGENT_STRATEGY: {agent.get('strategy')}\nTOP_K: {k}\n\n"
        'Return ONLY:\n{"entities": ["<exact candidate>", "..."]}'
    )

    if "gemma" in call_model.lower():
        return [{"role": "user", "content": f"{sys}\n\n{usr}"}]
    return [{"role": "system", "content": sys}, {"role": "user", "content": usr}]


def heuristic_links(entity_names: List[str], entity_meta: Dict[str, Dict[str, Any]], k: int) -> List[str]:
    """Fallback when the LLM returns no usable name: most mentioned entities first."""
    sup = {n for n, m in entity_meta.items() if m.get("is_support", 0) == 1}
    qhit = {n for n, m in entity_meta.items() if m.get("is_qhit", 0) == 1}
    base = list(sup) + [n for n in qhit if n not in sup]
    rest = sorted(
        [n for n in entity_names if n not in set(base)],
        key=lambda n: (-int(entity_meta.get(n, {}).get('mentions', 0)), n.lower())
    )
    return (base + rest)[:k]


class ReplayLinkConnector:
    """Feeds agent->entity replies produced beforehand in one offline batch into the normal graph builder."""

    use_llm = True

    def __init__(self, raw_by_agent: Dict[str, str]):
        self.raw_by_agent = raw_by_agent

    def choose(self, agent, question, context, entity_names, entity_meta, rel_triples=None, top_k=None, replica_idx=None) -> List[str]:
        k = int(top_k or agent.get("top_k", 50))
        picked = _normalize_llm_output(self.raw_by_agent.get(agent["id"], ""), entity_names, k)
        return picked or heuristic_links(entity_names, entity_meta, k)


class AgentLLMConnector:
    def __init__(self, use_llm: bool = True, temperature: float = 0.0, max_tokens: int = 400):
        self.use_llm = bool(use_llm) and bool(_CLIENTS)
        self.model = os.environ.get("LLM_MODEL", "").strip() or "gpt-4o-mini"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = _CLIENT_SINGLETON if self.use_llm else None

    def choose(
        self,
        agent: Dict[str, Any],
        question: str,
        context: str,
        entity_names: List[str],
        entity_meta: Dict[str, Dict[str, Any]],
        rel_triples: Optional[List[Tuple[str, str, str]]] = None,
        top_k: Optional[int] = None,
        replica_idx: Optional[int] = None,
    ) -> List[str]:
        k = int(top_k or agent.get("top_k", 50))

        # ---- LLM path via OpenAI (synchronous) ----
        if self.use_llm and self._client is not None:
            call_model = os.environ.get("LLM_MODEL", "").strip() or agent.get("model") or self.model
            messages = link_messages(agent, question, context, entity_names, entity_meta, rel_triples, k, call_model)

            _throttle_until_available(messages, self.max_tokens)
            client = _pick_client(replica_idx) or self._client
            resp = client.chat.completions.create(
                model=call_model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )
            raw = (resp.choices[0].message.content or "").strip()
            picked = _normalize_llm_output(raw, entity_names, k)
            if picked:
                return picked

        # ---- Heuristic fallback ----
        return heuristic_links(entity_names, entity_meta, k)
