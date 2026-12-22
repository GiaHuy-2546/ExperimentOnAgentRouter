# -*- coding: utf-8 -*-
"""
OpenAILLM: Together Chat wrapper（保持类名/接口不变，适配 Trainer）
- 为每个 agent 选择具体 Together 模型
- ask_json() / answer() 都返回/使用: {"answer": "<短答案>"}（不含 boxed）
- 提供异步并发封装：ask_json_async / answer_async / answer_batch_async
"""

import os
import re
import json
import asyncio
import threading
from typing import Dict, Any, Iterable, List
from concurrent.futures import ThreadPoolExecutor


class OpenAILLM:
    """
    Together Chat wrapper
    """

    BACKBONE_MODEL_MAP: Dict[str, str] = {
        "BACKBONE::qwen2p5_3b":  "Qwen/Qwen2.5-3B-Instruct",
        "BACKBONE::llama3p2_3b": "meta-llama/Llama-3.2-3B-Instruct",
        "BACKBONE::gemma2_2b":   "google/gemma-2-2b-it",
        "BACKBONE::phi3p5_mini": "microsoft/Phi-3.5-mini-instruct",
    }

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-3B-Instruct",
        temperature: float = 0.9,
        max_tokens: int = 256,
        log_dir: str = "llm_logs",
        stream: bool = False,
        max_workers: int = 8,  # 新增：线程池并发度
        lang: str = "en",      # "en" (Baseline) | "vi" (Vietnamese QA prompt)
    ):
        self.default_model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.stream = bool(stream)
        self.lang = (lang or "en").strip().lower()

        self._clients: List[Any] = []
        self._client = None
        self._rr_idx = 0
        self._rr_lock = threading.Lock()
        self._log_lock = threading.Lock()

        urls_raw = os.environ.get("OPENAI_BASE_URLS", "").strip()
        urls = [u.strip() for u in urls_raw.split(",") if u.strip()] if urls_raw else []
        if not urls:
            single_url = os.environ.get("OPENAI_BASE_URL", "").strip()
            if single_url:
                urls = [single_url]

        if urls:
            try:
                from openai import OpenAI
                api_key = os.environ.get("OPENAI_API_KEY", "").strip() or "EMPTY"
                self._clients = [OpenAI(base_url=u, api_key=api_key, timeout=120.0) for u in urls]
                self._client = self._clients[0]
            except Exception:
                self._clients = []
                self._client = None
        elif os.environ.get("TOGETHER_API_KEY"):
            try:
                from together import Together
                c = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
                self._clients = [c]
                self._client = c
            except Exception:
                self._clients = []
                self._client = None
        elif os.environ.get("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                c = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=120.0)
                self._clients = [c]
                self._client = c
            except Exception:
                self._clients = []
                self._client = None

        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir

        # 由 Trainer 注入：id -> {role, prompt, backbone_id, model}
        self.agent_cfg: Dict[str, Dict[str, str]] = {}
        # 解析后：id -> Together 模型名
        self.agent_models: Dict[str, str] = {}

        # 线程池（供 asyncio 调用阻塞 API）
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))

    # ---------- utils ----------
    def available(self) -> bool:
        return bool(self._clients)

    def _get_client(self):
        if not self._clients:
            return None
        if len(self._clients) == 1:
            return self._clients[0]
        with self._rr_lock:
            c = self._clients[self._rr_idx % len(self._clients)]
            self._rr_idx += 1
            return c

    def set_agents(self, agents_cfg: Dict[str, Dict[str, str]]):
        self.agent_cfg = agents_cfg or {}
        self.agent_models.clear()
        for aid, cfg in self.agent_cfg.items():
            explicit_model = str(cfg.get("model", "")).strip()
            if explicit_model:
                self.agent_models[aid] = explicit_model
                continue
            bb = str(cfg.get("backbone_id", "")).strip()
            if bb and bb in self.BACKBONE_MODEL_MAP:
                self.agent_models[aid] = self.BACKBONE_MODEL_MAP[bb]
            else:
                self.agent_models[aid] = self.default_model

    @staticmethod
    def _canon_text(s: str) -> str:
        s = str(s or "").strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def _log(self, payload: Dict[str, Any]):
        path = os.path.join(self.log_dir, "together_request_logs.jsonl")
        try:
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            with self._log_lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            pass

    @staticmethod
    def _json_schema_plain() -> Dict[str, Any]:
        # 极简：只定义必须字段，不加 minLength/maxLength/pattern/additionalProperties/strict
        return {
            "name": "AnswerSchema",
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"}
                },
                "required": ["answer"]
            }
        }

    @staticmethod
    def _limit_words(s: str, max_words: int) -> str:
        toks = s.split()
        if max_words > 0 and len(toks) > max_words:
            toks = toks[:max_words]
        return " ".join(toks)

    @staticmethod
    def _unwrap_answer_text(txt: str) -> str:
        s = (txt or "").strip()
        if not s:
            return s
        # 若文本内含 JSON，对 {} 做一次提取
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            frag = m.group(0)
            try:
                obj = json.loads(frag)
                if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                    return obj["answer"].strip()
            except Exception:
                pass
        # 若整段是 JSON 字符串
        try:
            maybe = json.loads(s)
            if isinstance(maybe, dict) and isinstance(maybe.get("answer"), str):
                return maybe["answer"].strip()
        except Exception:
            pass
        return s

    def _force_plain_json(self, data: Dict[str, Any], max_answer_words: int) -> Dict[str, Any]:
        """
        不管上游返回什么，最后强制得到: {"answer": "<≤N词的短答案>"}（不含 boxed）
        """
        if isinstance(data, dict) and isinstance(data.get("answer", None), str):
            ans = data.get("answer", "")
        else:
            # 兜底：把整体串化
            ans = self._canon_text(json.dumps(data, ensure_ascii=False))

        ans = self._canon_text(ans)
        # 去掉引号/收尾符号
        ans = ans.strip().strip('"').strip("'").strip()
        # 限制词数
        ans = self._limit_words(ans, max_answer_words)
        # 非空保障
        if not ans:
            ans = "No answer"
            print(f"No answer in _force_plain_json")
        return {"answer": ans, "_raw_answer": data.get("answer", "") if isinstance(data, dict) else ""}

    def _choice_meta(self, resp):
        try:
            ch = resp.choices[0]
            return getattr(ch, "finish_reason", None), getattr(resp, "usage", None)
        except Exception:
            return None, None

    @staticmethod
    def _parse_json_object(txt: str) -> Dict[str, Any]:
        """Parse a JSON dict from raw text, tolerating markdown fences or surrounding text."""
        s = (txt or "").strip()
        if not s:
            raise ValueError("Empty response text")
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        start = s.find("{")
        if start >= 0:
            obj, _ = json.JSONDecoder().raw_decode(s[start:])
            if isinstance(obj, dict):
                return obj
        raise ValueError(f"Could not parse JSON object from: {s[:120]!r}")

    @staticmethod
    def _build_messages(model: str, system: str, user: str) -> List[Dict[str, str]]:
        # Gemma 2 chat templates reject the 'system' role; fold system instructions into 'user'.
        if "gemma" in (model or "").lower():
            return [{"role": "user", "content": f"{system}\n\n{user}".strip()}]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _is_context_length_error(err: Exception) -> bool:
        s = str(err or "").lower()
        return any(k in s for k in (
            "maximum context length",
            "context_length_exceeded",
            "max_model_len",
            "longer than",
            "too many tokens",
            "maximum input length",
            "exceeds the maximum",
        ))

    @staticmethod
    def _shrink_context_in_user(user: str, keep_ratio: float = 0.72) -> str:
        """Trim ONLY the context block while preserving the question & instructions."""
        for start_tok, end_tok in (
            ("NGỮ CẢNH:\n", "\n\nCÂU HỎI:\n"),
            ("CONTEXT:\n", "\n\nQUESTION:\n"),
        ):
            i0 = user.find(start_tok)
            i1 = user.find(end_tok)
            if i0 >= 0 and i1 > i0 + len(start_tok) + 200:
                ctx_start = i0 + len(start_tok)
                ctx = user[ctx_start:i1]
                new_len = max(200, int(len(ctx) * keep_ratio))
                if new_len < len(ctx):
                    return user[:ctx_start] + ctx[:new_len] + user[i1:]
        if len(user) > 400:
            return user[: max(400, int(len(user) * keep_ratio))]
        return user

    # ---------- 主调用：拿 JSON ----------
    def ask_json(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        if not self.available():
            raise RuntimeError("LLM client not available (no key, base_url, or import failure).")

        cur_user = user
        msgs = self._build_messages(model, system, cur_user)
        client = self._get_client()

        # --- 针对 OSS 模型：不传 response_format，不做任何 post-process，直接回原文 ---
        model_lc = (model or "").lower()
        is_oss = ("gpt-oss" in model_lc) or ("oss" in model_lc and "openai/" in model_lc)
        if is_oss:
            resp = client.chat.completions.create(
                model=model,
                messages=msgs,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
            )
            raw_txt = (resp.choices[0].message.content or "").strip()
            unwrapped = self._unwrap_answer_text(raw_txt)   # ← 把 {"answer":"..."} 解成 "..."
            out = {"answer": unwrapped}                     # ← 返回干净答案
            self._log({"phase": "raw_no_rf", "model": model, "raw": raw_txt, "unwrapped": unwrapped})
            fr, usage = self._choice_meta(resp)
            return out

        # --- 非 OSS 模型：三级策略 + 超长上下文自动截断重试 ---
        for shrink_try in range(4):
            msgs = self._build_messages(model, system, cur_user)
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=msgs,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    top_p=1.0,
                    stream=False,
                    response_format={"type": "json_schema", "json_schema": self._json_schema_plain()},
                )
                txt = (resp.choices[0].message.content or "").strip()
                data = self._parse_json_object(txt)
                out = self._force_plain_json(data, max_answer_words)
                self._log({"phase": "json_schema", "model": model, "raw": txt, "out": out})
                return out
            except Exception as e1:
                self._log({"phase": "json_schema", "model": model, "error": str(e1), "shrink_try": shrink_try})
                if self._is_context_length_error(e1) and shrink_try < 3:
                    nxt = self._shrink_context_in_user(cur_user, keep_ratio=0.72)
                    if len(nxt) < len(cur_user):
                        cur_user = nxt
                        continue
                break

        msgs = self._build_messages(model, system, cur_user)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=msgs,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
                response_format={"type": "json_object"},
            )
            txt = (resp.choices[0].message.content or "").strip()
            data = self._parse_json_object(txt)
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "json_object", "model": model, "raw": txt, "out": out})
            return out
        except Exception as e2:
            self._log({"phase": "json_object", "model": model, "error": str(e2)})

        try:
            fallback_msgs = self._build_messages(model, f"{system}\nOutput ONLY one JSON object with key 'answer'.", cur_user)
            resp = client.chat.completions.create(
                model=model,
                messages=fallback_msgs,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
            )
            txt = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            data = json.loads(m.group(0)) if m else {"answer": txt}
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "raw": txt, "out": out})
            return out
        except Exception as e3:
            out = self._force_plain_json({"answer": ""}, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "error": str(e3), "out": out})
            return out

    # ========= 答案质量判定 =========
    def _is_blank_or_unknown(self, s) -> bool:
        """
        判定答案是否为空或“无效占位词”
        """
        if s is None:
            return True
        if not isinstance(s, str):
            s = str(s)
        t = s.strip().strip('"').strip("'")
        if not t:
            return True
        bad = {"no answer", "none", "null", "n/a", "unknown"}
        return t.lower() in bad

    def _build_qa_prompts(
        self,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        max_answer_words: int,
        is_async: bool = False,
    ):
        if self.lang == "vi":
            system_prompt = (
                "Bạn là một tác tử hỏi đáp (QA) tiếng Việt chính xác.\n"
                f"Vai trò của bạn: {agent_role}.\n"
                f"Cách tư duy của bạn: {agent_prompt}\n"
                "Cho ngữ cảnh và câu hỏi, chỉ trả về DUY NHẤT một đối tượng JSON:\n"
                '{"answer": "<câu trả lời ngắn gọn chính xác>"}\n'
                "Quy tắc BẮT BUỘC:\n"
                f"1. Trả lời bằng thực thể hoặc cụm từ ngắn gọn chính xác nhất trích từ ngữ cảnh (tối đa {max_answer_words} từ).\n"
                "2. Nếu câu hỏi là câu hỏi đúng/sai (ví dụ: '... phải không?', 'Có phải ... không?'), chỉ trả lời đúng một từ: \"đúng\" hoặc \"không\".\n"
                "3. KHÔNG giải thích, KHÔNG viết câu dài dòng thừa chữ, KHÔNG trả về rỗng hay 'No answer'/'không rõ'.\n"
                "4. Luôn giữ đúng dấu tiếng Việt và chỉ xuất đúng 1 JSON có khóa 'answer'."
            )
            user_prompt = (
                f"NGỮ CẢNH:\n{context}\n\n"
                f"CÂU HỎI:\n{question}\n\n"
                "Chỉ trả về DUY NHẤT một đối tượng JSON dạng {\"answer\": \"<câu trả lời ngắn>\"}."
            )
            return system_prompt, user_prompt

        if is_async:
            system_prompt = (
                "You are a QA agent."
                f"Your role is: {agent_role}."
                f"Your way of thinking and acting is as follows: {agent_prompt}."
                " Given a question and context, output ONLY one JSON object:\n"
                '{"answer": "<short factual answer>"}\n'
                "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
                "- NEVER explain. NEVER return empty. No sentences or verbs."
                f"- Keep the answer ≤ {max_answer_words} words.\n"
                "Here are the rules you must **STRICTLY** follow:"
                "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
                "2. If the question is yes/no, respond strictly with yes or no only."
                "3. For year ranges, never use hyphens; instead, use “from XXXX to YYYY” or “XXXX until YYYY”."
                "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
                "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
                "6. You MUST NOT output any of: unknown, N/A, none, null, or placeholders. If uncertain, choose the single best-supported entity from the context."
            )
            user_prompt = (
                "Please act as Role A and answer the question based on the context."
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}\n\n"
                "Return ONLY one JSON object with the key 'answer'."
                "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
                "Do NOT output unknown/N/A/none/null or any placeholder; if uncertain, pick the best-supported entity from the context."
            )
        else:
            system_prompt = (
                "You are a QA agent."
                f"Your role is: {agent_role}."
                f"Your way of thinking and acting is as follows: {agent_prompt}."
                " Given a question and context, output ONLY one JSON object:\n"
                '{"answer": "<short factual answer>"}\n'
                "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
                "- NEVER explain. NEVER return empty. No sentences or verbs."
                f"- Keep the answer ≤ {max_answer_words} words.\n"
                "Here are the rules you must **STRICTLY** follow:"
                "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
                "2. If the question is yes/no, respond strictly with yes or no only."
                "3. For year ranges, never use hyphens; instead, use “from XXXX to YYYY” or “XXXX until YYYY”."
                "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
                "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
                "6. You must output an answer no less than one word, never return empty. That means you can't output empty spaces or punctuation only."
            )
            user_prompt = (
                "Please act as Role A and answer the question based on the context."
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}\n\n"
                "Return ONLY one JSON object with the key 'answer'."
                "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
                "If you want to output an answer with no semantics, that's not allowed. Try your best to give a meaningful answer."
            )
        return system_prompt, user_prompt

    # ---------- 训练入口：返回短答案（同步，带重试） ----------
    def answer(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str,
        relation_block: str,
        max_answer_words: int = 12
    ) -> str:
        """
        返回纯文本短答案（不含 boxed），便于与 gold 对齐
        若答案为空或为 No answer/None/Null/N/A/unknown（大小写不敏感），则最多重试 5 次（含首次）。
        """
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)
        system_prompt, user_prompt = self._build_qa_prompts(
            agent_role, agent_prompt, question, context, max_answer_words, is_async=False
        )

        max_attempts = 1
        last_raw = ""
        last_out: Dict[str, Any] = {}

        for attempt in range(1, max_attempts + 1):
            data = self.ask_json(model, system_prompt, user_prompt, max_answer_words=max_answer_words)
            last_out = data if isinstance(data, dict) else {}
            ans = self._canon_text(last_out.get("answer", "")) if isinstance(last_out, dict) else ""
            last_raw = last_out.get("_raw_answer", "") if isinstance(last_out, dict) else ""

            if not self._is_blank_or_unknown(ans):
                self._log({
                    "phase": "final_answer",
                    "model": model,
                    "agent_id": agent_id,
                    "attempt": attempt,
                    "answer": ans,
                    "raw_answer": last_raw
                })
                return ans

            self._log({
                "phase": "retry_answer_blank_or_unknown",
                "model": model,
                "agent_id": agent_id,
                "attempt": attempt,
                "reason": "blank_or_unknown",
                "got": (ans or "").strip()
            })

        fallback = "No answer"
        # print(f"[Warn] Agent {agent_id} all {max_attempts} attempts got blank/unknown answer, use fallback '{fallback}'")
        self._log({
            "phase": "final_answer_fallback",
            "model": model,
            "agent_id": agent_id,
            "attempt": max_attempts,
            "answer": fallback,
            "raw_answer": last_raw
        })
        return fallback

    # ---------- 新增：异步 ask_json ----------
    async def ask_json_async(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        """
        在事件循环中，把同步 ask_json 丢到线程池执行，实现异步接口。
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.ask_json(model, system, user, max_answer_words)
        )

    # ---------- 新增：异步 answer（含同样的空/unknown 重试） ----------
    async def answer_async(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str,
        relation_block: str,
        max_answer_words: int = 12
    ) -> str:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)
        system_prompt, user_prompt = self._build_qa_prompts(
            agent_role, agent_prompt, question, context, max_answer_words, is_async=True
        )

        max_attempts = 1
        last_raw = ""
        last_out: Dict[str, Any] = {}

        for attempt in range(1, max_attempts + 1):
            data = await self.ask_json_async(model, system_prompt, user_prompt, max_answer_words=max_answer_words)
            last_out = data if isinstance(data, dict) else {}
            ans = self._canon_text(last_out.get("answer", "")) if isinstance(last_out, dict) else ""
            last_raw = last_out.get("_raw_answer", "") if isinstance(last_out, dict) else ""

            if not self._is_blank_or_unknown(ans):
                self._log({
                    "phase": "final_answer_async",
                    "model": model,
                    "agent_id": agent_id,
                    "attempt": attempt,
                    "answer": ans,
                    "raw_answer": last_raw
                })
                return ans

            self._log({
                "phase": "retry_answer_blank_or_unknown_async",
                "model": model,
                "agent_id": agent_id,
                "attempt": attempt,
                "reason": "blank_or_unknown",
                "got": (ans or "").strip()
            })

        fallback = "No answer"
        # print(f"[Warn] Agent {agent_id} all {max_attempts} attempts got blank/unknown answer, use fallback '{fallback}'")
        self._log({
            "phase": "final_answer_fallback_async",
            "model": model,
            "agent_id": agent_id,
            "attempt": max_attempts,
            "answer": fallback,
            "raw_answer": last_raw
        })
        return fallback

    # ---------- 新增：批量并发 ----------
    async def answer_batch_async(self, jobs: Iterable[Dict[str, Any]], concurrency: int = 8) -> List[str]:
        """
        并发跑多个 answer_async。
        jobs: 可迭代的字典，每个包含 answer_async 需要的参数键：
            {
              "agent_id": ..., "agent_role": ..., "agent_prompt": ...,
              "question": ..., "context": ..., "entity_block": "", "relation_block": "",
              "max_answer_words": 12
            }
        concurrency: 同时飞多少个请求（受线程池 max_workers 与服务端限速影响）
        """
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        async def _one(job: Dict[str, Any]) -> str:
            async with sem:
                return await self.answer_async(**job)

        tasks = [asyncio.create_task(_one(j)) for j in jobs]
        return await asyncio.gather(*tasks, return_exceptions=False)
