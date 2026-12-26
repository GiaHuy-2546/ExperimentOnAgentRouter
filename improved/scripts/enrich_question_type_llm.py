
# Process sample JSON files: for each file, classify the question content type
# using ONLY the question and optional context (no gold answer, preventing leakage).
#
# Usage:
#   python scripts/enrich_question_type_llm.py \
#     --in_dir /path/to/in_jsons \
#     --out_dir /path/to/out_jsons \
#     --model Qwen/Qwen2.5-3B-Instruct

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import OrderedDict
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

PROMPT_TEMPLATE = """You are a strict classifier.
I will give you a question and optional context.
Classify the question into exactly one of the following types:

- wordmatching
- paraphrasing
- inference
- bridge
- descriptive
- temporal
- numeric
- other

Rules:
- Use the context only to help decide the type.
- Return exactly one label from the list above.
- Use lowercase only, no quotes, no punctuation, no extra words.

Context:
{context}

Question: {question}
"""

TASK_TYPE_SETS = {
    "default": [
        "wordmatching", "paraphrasing", "inference", "bridge",
        "descriptive", "temporal", "numeric", "other",
    ],
    "newsqa": [
        "wordmatching", "paraphrasing", "inference", "bridge",
        "descriptive", "temporal", "numeric", "other",
    ],
    "vimqa": [
        "yes_no", "bridge_person", "bridge_location", "bridge_time",
        "bridge_number", "bridge_entity", "comparison", "other",
    ],
    "viquad": [
        "person", "location", "time", "number",
        "reason", "definition", "fact_entity", "other",
    ],
}

VALID_TYPES = set(TASK_TYPE_SETS["default"])
DEFAULT_FALLBACK = "other"


def _normalize_prediction(text: str, valid_types=None) -> str:
    """Keep only a single valid option; fallback to DEFAULT_FALLBACK if invalid."""
    vt = valid_types if valid_types is not None else VALID_TYPES
    if not text:
        return DEFAULT_FALLBACK
    t = text.strip().split()[0].strip().strip(",.;:!?\"'").lower()
    if t in vt:
        return t
    low = text.lower()
    for opt in vt:
        if opt in low:
            return opt
    return DEFAULT_FALLBACK


def _stringify_context(ctx) -> str:
    """Convert context of various shapes (str/list/dict/other) into a readable string."""
    if not ctx:
        return ""
    try:
        if isinstance(ctx, str):
            return ctx.strip()
        if isinstance(ctx, list):
            parts = []
            for item in ctx:
                if isinstance(item, str):
                    parts.append(item.strip())
                elif isinstance(item, dict):
                    parts.append("\n".join(f"{k}: {v}" for k, v in item.items()))
                else:
                    parts.append(str(item))
            return "\n\n".join(p for p in parts if p)
        if isinstance(ctx, dict):
            return json.dumps(ctx, ensure_ascii=False, indent=2)
        return str(ctx)
    except Exception:
        return str(ctx)


def classify_question(
    client,
    model: str,
    question: str,
    context: str,
    max_context_chars: int = 2000,
    task: str = "default",
) -> str:
    """Call an OpenAI-compatible LLM to classify the question type without using gold answers."""
    labels = TASK_TYPE_SETS.get((task or "default").lower(), TASK_TYPE_SETS["default"])
    valid_set = set(labels)
    ctx_short = (context or "")[:max_context_chars]
    if task in ("vimqa", "viquad"):
        bullet_list = "\n".join(f"- {lb}" for lb in labels)
        prompt = (
            "You are a strict Vietnamese QA question-type classifier.\n"
            "Classify the Vietnamese question into exactly ONE label from:\n"
            f"{bullet_list}\n\n"
            "Rules:\n"
            "- Return ONLY the exact label in lowercase, no quotes, no explanation.\n"
            f"Context:\n{ctx_short}\n\nQuestion: {question}\n"
        )
    else:
        prompt = PROMPT_TEMPLATE.format(question=question, context=ctx_short)
    if "gemma" in (model or "").lower():
        messages = [{"role": "user", "content": f"You are a strict classifier.\n\n{prompt}"}]
    else:
        messages = [
            {"role": "system", "content": "You are a strict classifier."},
            {"role": "user", "content": prompt},
        ]
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=16,
    )
    raw = (resp.choices[0].message.content or "").strip()
    return _normalize_prediction(raw, valid_types=valid_set)


def _insert_after_question(od: OrderedDict, key: str, value):
    """
    将新键尽量插入到 "question" 之后；若没有 "question"，则追加到末尾。
    仅在原本没有该 key 时调用。
    """
    if key in od:
        return  # 已存在就不处理位置
    new_od = OrderedDict()
    inserted = False
    for k, v in od.items():
        new_od[k] = v
        if k == "question" and not inserted:
            new_od[key] = value
            inserted = True
    if not inserted:
        new_od[key] = value
    od.clear()
    od.update(new_od)


def classify_question_heuristic(question: str, task: str = "default") -> str:
    """Zero-LLM lightweight question-type classifier (for zero-LLM Phase 1 pipelines)."""
    q = (question or "").strip().lower()
    if task == "vimqa":
        if any(k in q for k in ("phải không", "có phải", "đúng không", "hay không", "có cùng")):
            return "yes_no"
        if any(k in q for k in ("hơn", "nhiều hơn", "ít hơn", "lớn hơn", "nhỏ hơn", "già hơn", "trẻ hơn", "cùng")):
            return "comparison"
        if any(k in q for k in ("ai", "người nào", "nhân vật nào", "tác giả", "đạo diễn", "ca sĩ", "diễn viên")):
            return "bridge_person"
        if any(k in q for k in ("ở đâu", "tỉnh nào", "nước nào", "quốc gia", "thành phố", "châu lục", "địa điểm")):
            return "bridge_location"
        if any(k in q for k in ("khi nào", "năm nào", "ngày nào", "tháng nào", "thế kỷ")):
            return "bridge_time"
        if any(k in q for k in ("bao nhiêu", "mấy", "thứ mấy", "số lượng")):
            return "bridge_number"
        return "bridge_entity"
    if task == "viquad":
        if any(k in q for k in ("ai", "người nào", "nhân vật nào", "chức vụ")):
            return "person"
        if any(k in q for k in ("ở đâu", "nơi nào", "tỉnh", "thành phố", "quốc gia", "khu vực", "địa lý")):
            return "location"
        if any(k in q for k in ("khi nào", "năm nào", "ngày nào", "thời gian", "thời kỳ", "giai đoạn")):
            return "time"
        if any(k in q for k in ("bao nhiêu", "mấy", "tỷ lệ", "số lượng", "phần trăm")):
            return "number"
        if any(k in q for k in ("tại sao", "vì sao", "nguyên nhân", "lý do")):
            return "reason"
        if any(k in q for k in ("là gì", "được hiểu là", "nghĩa là", "khái niệm")):
            return "definition"
        return "fact_entity"
    # English NewsQA fallback
    if any(q.startswith(w) for w in ("when ", "what year", "what date")):
        return "temporal"
    if any(q.startswith(w) for w in ("how many", "how much", "how old", "what percentage")):
        return "numeric"
    if any(q.startswith(w) for w in ("why ", "how did", "how does")):
        return "inference"
    if any(q.startswith(w) for w in ("who ", "where ", "what ")):
        return "wordmatching"
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--glob", default="*.json", help="Pattern for input files (default: *.json)")
    p.add_argument("--model", default="", help="Model ID (default: $LLM_MODEL or gpt-4o-mini)")
    p.add_argument("--concurrency", type=int, default=16, help="Concurrent classification workers")
    p.add_argument("--skip_if_exists", action="store_true", help="Skip if output file already exists")
    p.add_argument("--task", type=str, default="default", choices=["default", "newsqa", "vimqa", "viquad"])
    p.add_argument("--mode", type=str, default="llm", choices=["llm", "heuristic"],
                   help="'llm' = OpenAI/vLLM classifier; 'heuristic' = zero-LLM keyword classifier")
    args = p.parse_args()

    if not args.in_dir.exists():
        print(f"[Error] Input dir not found: {args.in_dir}", file=sys.stderr)
        sys.exit(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clients = []
    model = ""
    if args.mode == "llm":
        if OpenAI is None:
            raise ImportError("openai package is required when --mode llm")
        urls_raw = os.environ.get("OPENAI_BASE_URLS", "").strip()
        urls = [u.strip() for u in urls_raw.split(",") if u.strip()] if urls_raw else []
        if not urls:
            single = os.environ.get("OPENAI_BASE_URL", "").strip()
            if single:
                urls = [single]
        api_key = os.environ.get("OPENAI_API_KEY", "").strip() or ("EMPTY" if urls else None)
        clients = [OpenAI(base_url=u, api_key=api_key, timeout=120.0) for u in urls] if urls else [OpenAI(api_key=api_key, timeout=120.0)]
        model = args.model.strip() or os.environ.get("LLM_MODEL", "").strip() or "gpt-4o-mini"

    in_files = sorted(args.in_dir.glob(args.glob))
    if not in_files:
        print(f"[Warn] No files matched {args.glob} under {args.in_dir}")
        return

    def _process_one(idx_src):
        idx, src = idx_src
        dst = args.out_dir / src.name
        if args.skip_if_exists and dst.exists():
            return "skip", src.name, None
        try:
            with src.open("r", encoding="utf-8") as f:
                data = json.load(f, object_pairs_hook=OrderedDict)

            q = (data.get("question") or "").strip()
            ctx_text = _stringify_context(data.get("context"))
            if not q:
                raise ValueError("Missing question")

            if args.mode == "heuristic":
                predicted = classify_question_heuristic(q, task=args.task)
            else:
                cli = clients[idx % len(clients)]
                predicted = classify_question(cli, model, q, ctx_text, task=args.task)

            # 写入/更新 "question type"
            if "question type" not in data or not str(data.get("question type", "")).strip():
                _insert_after_question(data, "question type", predicted)
            else:
                old_qt = str(data.get("question type")).strip()
                new_qt = f"{old_qt}::{predicted}"
                data["question type"] = new_qt

            with dst.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return "ok", src.name, None
        except Exception as e:
            return "fail", src.name, str(e)

    ok, fail = 0, 0
    max_w = max(1, int(args.concurrency))
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        futs = [ex.submit(_process_one, (i, src)) for i, src in enumerate(in_files)]
        for fut in as_completed(futs):
            status, name, err = fut.result()
            if status == "ok":
                ok += 1
            elif status == "fail":
                print(f"[Error] {name}: {err}", file=sys.stderr)
                fail += 1

    print(f"[Done] Wrote {ok} files to {args.out_dir} ({fail} failed).")


if __name__ == "__main__":
    main()
