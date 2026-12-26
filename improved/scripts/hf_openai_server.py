# -*- coding: utf-8 -*-
"""
Lightweight OpenAI-compatible server using HuggingFace `transformers` + FastAPI/uvicorn.
Optimized for Kaggle T4 x2:
- Multi-GPU data-parallel replicas (1 replica per CUDA GPU, e.g. cuda:0 & cuda:1)
- Dynamic micro-batching per GPU replica (amortizes FP32 weight reads across decode steps)
- JSON schema prefill + per-row early-stop once all rows form valid JSON objects
- Automatic OOM fallback from micro-batch to batch_size=1
"""
import argparse
import json
import queue
import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

app = FastAPI()
_req_queue: "queue.Queue" = queue.Queue()
_tokenizer = None
_model_id = ""


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, str]]
    temperature: Optional[float] = 0.3
    max_tokens: Optional[int] = 256
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    response_format: Optional[Dict[str, Any]] = None


@dataclass
class _PendingItem:
    prompt_text: str
    json_prefix: str
    max_new: int
    temp: float
    top_p: float
    fut: Future

    @property
    def batch_key(self):
        return (self.json_prefix, self.temp > 0.0, round(self.temp, 4), round(self.top_p, 4))


class _StopOnValidJsonBatch(StoppingCriteria):
    """Stop batched generation once EVERY row in the batch forms a valid JSON object."""

    def __init__(self, tokenizer, in_len: int, prefix: str, batch_size: int):
        self.tokenizer = tokenizer
        self.in_len = in_len
        self.prefix = prefix
        self.done = [False] * batch_size
        self._decoder = json.JSONDecoder()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] <= self.in_len:
            return False
        for i in range(len(self.done)):
            if self.done[i]:
                continue
            last_tok = self.tokenizer.decode([int(input_ids[i, -1])], skip_special_tokens=False)
            if "}" not in last_tok:
                continue
            gen_txt = self.tokenizer.decode(input_ids[i, self.in_len:], skip_special_tokens=True)
            try:
                obj, _ = self._decoder.raw_decode((self.prefix + gen_txt).lstrip())
                if isinstance(obj, dict):
                    self.done[i] = True
            except Exception:
                pass
        return all(self.done)


def _json_prefill_for(response_format: Optional[Dict[str, Any]]) -> str:
    if not isinstance(response_format, dict):
        return ""
    rf_type = str(response_format.get("type", "")).lower()
    if rf_type == "json_schema":
        schema_cfg = response_format.get("json_schema") or {}
        props = (schema_cfg.get("schema") or {}).get("properties") or {}
        if schema_cfg.get("name") == "AnswerSchema" or list(props.keys()) == ["answer"]:
            return '{"answer": "'
        return "{"
    if rf_type == "json_object":
        return "{"
    return ""


def _finalize_json_output(prefix: str, gen_text: str) -> str:
    full = (prefix + gen_text).strip()
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(full)
        if isinstance(obj, dict):
            return json.dumps(obj, ensure_ascii=False)
    except Exception:
        pass
    if prefix == '{"answer": "':
        cleaned = gen_text.strip()
        m = re.split(r'"\s*\}|\n', cleaned, maxsplit=1)
        ans = (m[0] if m else cleaned).strip().strip('"').strip("'")
        return json.dumps({"answer": ans}, ensure_ascii=False)
    return full


def _generate_batch(model, dev: str, batch: List[_PendingItem], max_input_tokens: int) -> List[str]:
    prompts = [it.prompt_text for it in batch]
    json_prefix = batch[0].json_prefix
    temp = batch[0].temp
    top_p = batch[0].top_p
    max_new = max(it.max_new for it in batch)
    if json_prefix == '{"answer": "':
        # Short factual QA JSON answers (<=20 words) never need 256 FP32 decode steps
        max_new = min(max_new, 64)

    inputs = _tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    ).to(dev)
    in_len = inputs["input_ids"].shape[1]

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new,
        "pad_token_id": _tokenizer.pad_token_id,
    }
    if json_prefix:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([
            _StopOnValidJsonBatch(_tokenizer, in_len, json_prefix, len(batch))
        ])
    if temp > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temp
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)

    results: List[str] = []
    for i in range(len(batch)):
        gen_ids = out_ids[i, in_len:]
        txt = _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if json_prefix:
            txt = _finalize_json_output(json_prefix, txt)
        results.append(txt)
    return results


def _gpu_worker(model, dev: str, max_batch: int, batch_wait_ms: int, max_input_tokens: int):
    carryover: Optional[_PendingItem] = None
    wait_sec = max(0.0, float(batch_wait_ms) / 1000.0)
    while True:
        if carryover is not None:
            first = carryover
            carryover = None
        else:
            first = _req_queue.get()

        batch = [first]
        deadline = time.monotonic() + wait_sec
        while len(batch) < max_batch:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                nxt = _req_queue.get(timeout=rem)
            except queue.Empty:
                break
            if nxt.batch_key == first.batch_key:
                batch.append(nxt)
            else:
                carryover = nxt
                break

        try:
            outputs = _generate_batch(model, dev, batch, max_input_tokens)
            for item, txt in zip(batch, outputs):
                if not item.fut.done():
                    item.fut.set_result(txt)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Graceful fallback: process items one-by-one
            for item in batch:
                try:
                    out_single = _generate_batch(model, dev, [item], max_input_tokens)[0]
                    if not item.fut.done():
                        item.fut.set_result(out_single)
                except Exception as e_single:
                    if not item.fut.done():
                        item.fut.set_exception(e_single)
        except Exception as e:
            for item in batch:
                if not item.fut.done():
                    item.fut.set_exception(e)


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": _model_id, "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    msgs = req.messages
    if "gemma" in _model_id.lower() and len(msgs) > 1 and msgs[0]["role"] == "system":
        msgs = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}] + msgs[2:]

    prompt_text = _tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    json_prefix = _json_prefill_for(req.response_format)
    if json_prefix:
        prompt_text = prompt_text + json_prefix

    item = _PendingItem(
        prompt_text=prompt_text,
        json_prefix=json_prefix,
        max_new=max(1, int(req.max_tokens or 256)),
        temp=float(req.temperature or 0.0),
        top_p=float(req.top_p or 1.0),
        fut=Future(),
    )
    _req_queue.put(item)
    text = item.fut.result(timeout=300)

    return {
        "id": "chatcmpl-hf",
        "object": "chat.completion",
        "model": _model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


def main():
    global _tokenizer, _model_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--max_batch", type=int, default=2, help="Max micro-batch size per GPU replica")
    ap.add_argument("--batch_wait_ms", type=int, default=25, help="Batching accumulation window in ms")
    ap.add_argument("--max_input_tokens", type=int, default=2048, help="Prompt truncation cap to avoid FP32 OOM")
    args = ap.parse_args()

    _model_id = args.model
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(args.dtype, torch.float32)

    _tokenizer = AutoTokenizer.from_pretrained(_model_id)
    _tokenizer.padding_side = "left"
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    print(
        f"[HF Server] Loading {_model_id} ({args.dtype}) onto {len(devices)} device(s): {devices} "
        f"| max_batch={args.max_batch}, wait_ms={args.batch_wait_ms}, max_in={args.max_input_tokens}"
    )

    for dev in devices:
        try:
            m = AutoModelForCausalLM.from_pretrained(
                _model_id,
                dtype=torch_dtype,
                attn_implementation="eager",
            ).to(dev)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(
                _model_id,
                torch_dtype=torch_dtype,
                attn_implementation="eager",
            ).to(dev)
        if getattr(m, "generation_config", None) is not None:
            m.generation_config.max_length = None
        m.eval()
        t = threading.Thread(
            target=_gpu_worker,
            args=(m, dev, max(1, int(args.max_batch)), int(args.batch_wait_ms), int(args.max_input_tokens)),
            daemon=True,
        )
        t.start()
        print(f"[HF Server] Micro-batch worker ready on {dev}")

    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
