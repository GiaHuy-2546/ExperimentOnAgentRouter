# -*- coding: utf-8 -*-
"""
Lightweight OpenAI-compatible server using HuggingFace `transformers` + FastAPI/uvicorn.
Used as a fallback on T4 GPUs where vLLM's Triton kernel hits 64KB shared memory limit (e.g. Gemma 2 in float32).
"""
import argparse
import threading
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM

app = FastAPI()
_model = None
_tokenizer = None
_model_id = ""
_lock = threading.Lock()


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

    with _lock:
        inputs = _tokenizer(prompt_text, return_tensors="pt").to(_model.device)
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
            out_ids = _model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[0][in_len:]
        text = _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return {
        "id": "chatcmpl-hf",
        "object": "chat.completion",
        "model": _model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


def main():
    global _model, _tokenizer, _model_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", type=str, default="float32")
    args = ap.parse_args()

    _model_id = args.model
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(args.dtype, torch.float32)

    _tokenizer = AutoTokenizer.from_pretrained(_model_id)
    _model = AutoModelForCausalLM.from_pretrained(
        _model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation="eager",
    )
    _model.eval()
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
