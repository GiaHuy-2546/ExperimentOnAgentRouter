# -*- coding: utf-8 -*-
"""
Lightweight OpenAI-compatible server using HuggingFace `transformers` + FastAPI/uvicorn.
Supports multi-GPU data parallelism: automatically loads one model replica per CUDA GPU
(e.g. cuda:0 and cuda:1 on Kaggle T4 x2) and dispatches concurrent requests across all GPUs.
"""
import argparse
import queue
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM

app = FastAPI()
_worker_pool: "queue.Queue" = queue.Queue()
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


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": _model_id, "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    msgs = req.messages
    if "gemma" in _model_id.lower() and len(msgs) > 1 and msgs[0]["role"] == "system":
        msgs = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}] + msgs[2:]

    prompt_text = _tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    max_new = max(1, int(req.max_tokens or 256))
    temp = float(req.temperature or 0.0)

    model, dev = _worker_pool.get()
    try:
        inputs = _tokenizer(prompt_text, return_tensors="pt").to(dev)
        in_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": max_new,
            "pad_token_id": _tokenizer.eos_token_id,
        }
        if temp > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = float(req.top_p or 1.0)
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[0][in_len:]
        text = _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    finally:
        _worker_pool.put((model, dev))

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
    args = ap.parse_args()

    _model_id = args.model
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(args.dtype, torch.float32)

    _tokenizer = AutoTokenizer.from_pretrained(_model_id)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    print(f"[HF Server] Loading {_model_id} ({args.dtype}) onto {len(devices)} device(s): {devices}")

    for dev in devices:
        m = AutoModelForCausalLM.from_pretrained(
            _model_id,
            torch_dtype=torch_dtype,
            attn_implementation="eager",
        ).to(dev)
        m.eval()
        _worker_pool.put((m, dev))
        print(f"[HF Server] Replica ready on {dev}")

    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
