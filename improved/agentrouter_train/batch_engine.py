# -*- coding: utf-8 -*-
"""
Offline batch generation for small LLMs on a T4, in plain PyTorch.

Almost all the time of this project's calls goes into reading 1,000-2,000 prompt tokens, not into writing the 5-10 answer
tokens. vLLM only has its Triton attention on a T4, which reads about 1,300 tokens per second, and it cannot run
Gemma 2 there at all. This engine does the same work with PyTorch's memory-efficient attention and three simple rules:

  - text shared by several prompts (instructions, an article, the 24 link requests of one question) is read once, also
    when groups are nested: requests on one question, and among them those with the same backbone description
  - prompts are read a few at a time, then all answers that fit in GPU memory are written together
  - finished sequences leave the batch, and writing a token does not copy what was read before
"""
import contextlib
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import torch


class Reply:
    __slots__ = ("text", "stop", "new_tokens", "prompt_tokens", "read_tokens")

    def __init__(self, text, stop, new_tokens, prompt_tokens, read_tokens):
        self.text, self.stop = text, stop                    # stop: the stop string, "eos", or None when the limit was reached
        self.new_tokens, self.prompt_tokens, self.read_tokens = new_tokens, prompt_tokens, read_tokens


def common_prefix(seqs: Sequence[Sequence[int]]) -> int:
    first, last = min(seqs), max(seqs)                       # the common prefix of all is the common prefix of these two
    n = min(len(first), len(last))
    for i in range(n):
        if first[i] != last[i]:
            return i
    return n


ROOM = 96                                                    # answer tokens reserved per sequence


def _cache(store, rows=slice(None), have=0):
    """
    A Transformers cache that writes into memory reserved beforehand: `store` holds one (keys, values) pair per layer, of
    shape [rows, heads, tokens, dim]. The first `have` token positions count as filled. Several caches can cover
    different rows of one store, and adding a token never copies the earlier ones.
    """
    from transformers.cache_utils import Cache, DynamicLayer

    class Reserved(DynamicLayer):
        def __init__(self, keys, values):
            super().__init__()
            self._k, self._v = keys, values
            self.device, self.dtype, self.is_initialized = keys.device, keys.dtype, True
            self._show(have)

        def _show(self, n):
            self._n, self.keys, self.values = n, self._k[:, :, :n], self._v[:, :, :n]

        def get_seq_length(self):
            return self._n

        def update(self, key_states, value_states, *args, **kwargs):
            a, b = self._n, self._n + key_states.size(-2)
            if b > self._k.size(2):                          # a long answer: make room for ROOM more tokens
                self._k, self._v = (torch.cat([x, x.new_zeros((x.size(0), x.size(1), ROOM, x.size(3)))], 2) for x in (self._k, self._v))
            self._k[:, :, a:b], self._v[:, :, a:b] = key_states, value_states
            self._show(b)
            return self.keys, self.values

        def batch_select_indices(self, indices):
            self._k, self._v = self._k[indices], self._v[indices]
            self._show(self._n)

    return Cache(layers=[Reserved(k[rows], v[rows]) for k, v in store])


def _one_token_attention(module, query, key, value, attention_mask=None, scaling=None, softcap=None, **_):
    """
    Attention for one new token per row. Models with fewer key/value heads than query heads (Qwen 2 to 16, Llama 8 to 24)
    are computed on the stored heads. The library first copies the whole cache once per query head group, at every step.
    """
    rows, heads, _, dim = query.shape
    q = query.reshape(rows, key.size(1), heads // key.size(1), dim)
    w = torch.matmul(q * (dim ** -0.5 if scaling is None else scaling), key.transpose(2, 3))
    if softcap is not None:
        w = torch.tanh(w / softcap) * softcap
    if attention_mask is not None:
        w = w.masked_fill(~attention_mask, float("-inf")) if attention_mask.dtype == torch.bool else w + attention_mask
    w = torch.softmax(w.float(), -1).to(value.dtype)
    return torch.matmul(w, value).reshape(rows, heads, 1, dim).transpose(1, 2), None


def _use_one_token_attention(model, attn: str):
    def wrap(base):
        if getattr(base, "handles_one_token", False):
            return base

        def attention(module, query, key, value, attention_mask, *args, **kwargs):
            f = _one_token_attention if query.size(2) == 1 else base
            return f(module, query, key, value, attention_mask, *args, **kwargs)

        attention.handles_one_token = True
        return attention

    if attn == "eager":
        code = sys.modules[type(model).__module__]
        code.eager_attention_forward = wrap(code.eager_attention_forward)
    else:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS.register(attn, wrap(ALL_ATTENTION_FUNCTIONS[attn]))


class BatchEngine:
    def __init__(self, hf_id: str, read_budget: int = 24000, wide_residual: bool = False, attn: str = "sdpa",
                 device: Optional[str] = None, dtype=torch.float16, seed: int = 0):
        """read_budget: prompt tokens read in one pass. How many answers are written together follows from the free GPU memory."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, attn_implementation=attn).to(self.device).eval()
        _use_one_token_attention(self.model, attn)
        self.read_budget, self.dtype = read_budget, dtype
        c = self.model.config
        heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.kv_shape = (c.num_hidden_layers, heads, dim)
        self.token_bytes = c.num_hidden_layers * heads * dim * 2 * torch.finfo(dtype).bits // 8
        # "eager" attention keeps a full score matrix per head in memory, so its passes are also limited by that size.
        self.max_scores = int(2.5e9 / 10 / c.num_attention_heads) if attn == "eager" else None
        self.shrink = 1.0                                    # smaller after every out-of-memory error
        self.set_memory()
        self.wide_residual = wide_residual
        if wide_residual:
            # Gemma 2 overflows in float16 only in the sum that runs through the layers. That sum is kept in float32,
            # while every matrix product still runs in float16, which a T4 does several times faster than float32.
            self.model.get_input_embeddings().register_forward_hook(lambda m, i, out: out.float())
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        self.eos.discard(None)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else next(iter(self.eos))
        self._trigger: Dict[str, torch.Tensor] = {}

    def set_memory(self, leave_gb: float = 0.0):
        """Decide how many tokens can be kept in GPU memory when `leave_gb` belongs to another process."""
        if self.device.type == "cuda":
            free = torch.cuda.mem_get_info(self.device)[1] - 0.6e9 - sum(p.numel() * p.element_size() for p in self.model.parameters())
        else:
            free = 2 ** 31
        reading = self.read_budget * 80_000 + (2.5e9 if self.max_scores else 0)
        self.keep_budget = max(4000, int(0.92 * self.shrink * (free - reading - leave_gb * 1e9) / self.token_bytes))

    # ------------------------------------------------------------------ helpers
    def _amp(self):
        if self.wide_residual and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _trigger_tokens(self, stops: Sequence[str]) -> set:
        """Tokens whose text can end a stop string. Only after one of these is the text checked."""
        key = "".join(stops)
        if key not in self._trigger:
            chars = {s[-1] for s in stops}
            pieces = self.tok.batch_decode([[i] for i in range(len(self.tok))])
            self._trigger[key] = {i for i, p in enumerate(pieces) if any(c in p for c in chars)}
        return self._trigger[key]

    def _left_pad(self, seqs: Sequence[Sequence[int]]):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            if len(s):
                ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
                mask[i, width - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _forward(self, ids, mask, cache):
        pos = (mask.cumsum(1) - 1).clamp(min=0)[:, -ids.size(1):]
        with self._amp():
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()

    def _pick(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(-1)
        return torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=self.rng).squeeze(1)

    # ------------------------------------------------------------------ one batch
    def _reserve(self, rows: int, tokens: int):
        layers, heads, dim = self.kv_shape
        # Zeros, because padding positions are never written and must not hold NaN.
        return [tuple(torch.zeros((rows, heads, tokens, dim), dtype=self.dtype, device=self.device) for _ in range(2)) for _ in range(layers)]

    def _read(self, store, mask, texts: List[List[int]], end: int):
        """Read `texts`, one per row of the store, so that each ends at token position `end`. Returns the logits after the last token."""
        logits, a = [], 0
        while a < len(texts):
            b, wide = a, 0
            while b < len(texts):
                w = max(wide, len(texts[b]))
                size = (b + 1 - a) * w
                if b > a and (size > self.read_budget or self.max_scores and size * end > self.max_scores):
                    break
                b, wide = b + 1, w
            if wide:
                ids, m = self._left_pad(texts[a:b])
                mask[a:b, end - wide:end] = m
                logits.append(self._forward(ids, mask[a:b, :end], _cache(store, slice(a, b), end - wide)))
            a = b
        return torch.cat(logits) if logits else None

    @torch.inference_mode()
    def _run(self, levels, max_new: int, stops: Sequence[str], temperature: float):
        """levels: (texts, row of each text's parent on the level above). The last level has one text per request."""
        store, mask, end = None, None, 0
        for depth, (texts, parent) in enumerate(levels):
            width = end + max(map(len, texts))
            new = self._reserve(len(texts), width + (min(max_new, ROOM) if depth == len(levels) - 1 else 0))
            new_mask = torch.zeros((len(texts), width), dtype=torch.long, device=self.device)
            if end:                                          # continue from what the group above has already read
                idx = torch.tensor(parent, device=self.device)
                new_mask[:, :end] = mask[idx]
                for layer in range(len(new)):
                    for side in range(2):
                        new[layer][side][:, :, :end] = store[layer][side][idx]
            store, mask, end = new, new_mask, width
            del new
            logits = self._read(store, mask, texts, end)
        n, cache = len(levels[-1][0]), _cache(store, have=end)
        del store

        done: List[Optional[tuple]] = [None] * n
        made: List[List[int]] = [[] for _ in range(n)]
        trigger = self._trigger_tokens(stops) if stops else set()
        live = list(range(n))                                # which request each row of the batch belongs to
        for step in range(max_new):
            nxt = self._pick(logits, temperature)
            for row, tok in enumerate(nxt.tolist()):
                r = live[row]
                if done[r] is not None:
                    continue
                if tok in self.eos:
                    done[r] = (self.tok.decode(made[r], skip_special_tokens=True), "eos")
                    continue
                made[r].append(tok)
                if tok in trigger:
                    text = self.tok.decode(made[r], skip_special_tokens=True)
                    hits = [(text.find(s), -len(s), s) for s in stops if s in text]
                    if hits:
                        at, _, s = min(hits)
                        done[r] = (text[:at], s)
            keep = [row for row, r in enumerate(live) if done[r] is None]
            if not keep or step == max_new - 1:
                break
            if len(keep) <= 0.6 * len(live):
                idx = torch.tensor(keep, device=self.device)
                cache.batch_select_indices(idx)
                mask, nxt, live = mask[idx], nxt[idx], [live[k] for k in keep]
            mask = torch.cat([mask, mask.new_ones((len(live), 1))], 1)
            logits = self._forward(nxt.unsqueeze(1), mask, cache)
        return [(d if d is not None else (self.tok.decode(m_, skip_special_tokens=True), None)) + (len(m_),) for d, m_ in zip(done, made)]

    # ------------------------------------------------------------------ all requests
    @staticmethod
    def _shared(prompts, groups):
        """cut[i][d]: how many tokens prompt i shares with everything that has the same first d + 1 group keys."""
        cut = [[] for _ in prompts]
        for d in range(len(groups[0])):
            members = defaultdict(list)
            for i, g in enumerate(groups):
                members[g[:d + 1]].append(i)
            for ids in members.values():
                shortest = min(len(prompts[i]) for i in ids)
                # A request without company keeps its last part as short as the others', so that nobody is padded for it.
                c = min(common_prefix([prompts[i] for i in ids]) if len(ids) > 1 else shortest - 64, shortest - 1)
                for i in ids:
                    cut[i].append(max(c, cut[i][-1] if cut[i] else 0))
        return cut

    def _batches(self, prompts, groups, cut, max_new: int):
        """Lists of request numbers that are read and answered together, as many as fit in memory."""
        depth, room = len(groups[0]), min(max_new, ROOM)
        longest: Dict[tuple, int] = defaultdict(int)
        for i, g in enumerate(groups):
            for d in range(depth):
                longest[g[:d + 1]] = max(longest[g[:d + 1]], len(prompts[i]))
        order = sorted(range(len(prompts)), key=lambda i: [(-longest[groups[i][:d + 1]], str(groups[i][d])) for d in range(depth)] + [(-len(prompts[i]), "")])
        a = 0
        while a < len(order):
            wide, nodes, b = [0] * (depth + 1), [set() for _ in range(depth)], a
            while b < len(order) and b - a < 256:
                i = order[b]
                ends = [0] + cut[i] + [len(prompts[i])]
                w = [max(x, ends[d + 1] - ends[d]) for d, x in enumerate(wide)]
                size = (b + 1 - a) * (sum(w) + room)
                size += sum(len(nodes[d] | {groups[i][:d + 1]}) * sum(w[:d + 1]) for d in range(depth))
                if b > a and size > self.keep_budget:
                    break
                wide = w
                for d in range(depth):
                    nodes[d].add(groups[i][:d + 1])
                b += 1
            if b < len(order):                               # stop where a group ends, unless that wastes too much room
                for d in range(depth):
                    k = b
                    while k > a and groups[order[k]][:d + 1] == groups[order[k - 1]][:d + 1]:
                        k -= 1
                    if k - a >= 0.6 * (b - a):
                        b = k
                        break
            yield order[a:b]
            a = b

    @staticmethod
    def _levels(ids, prompts, groups, cut):
        """What each group shares, level by level, then what every request has for itself. Also counts the tokens read."""
        levels, above, start, read = [], [0] * len(ids), [0] * len(ids), [0] * len(ids)
        for d in range(len(groups[ids[0]])):
            row, texts, parent, rows = {}, [], [], []
            for k, i in enumerate(ids):
                key = groups[i][:d + 1]
                if key not in row:
                    row[key] = len(texts)
                    texts.append(prompts[i][start[k]:cut[i][d]])
                    parent.append(above[k])
                    read[k] += len(texts[-1])
                rows.append(row[key])
            levels.append((texts, parent))
            above, start = rows, [cut[i][d] for i in ids]
        levels.append(([prompts[i][s:] for i, s in zip(ids, start)], above))
        return levels, [r + len(t) for r, t in zip(read, levels[-1][0])]

    def generate(self, prompts: List[List[int]], groups: Optional[List[tuple]] = None, max_new: int = 64,
                 stops: Optional[Sequence[str]] = None, temperature: float = 0.0) -> List[Reply]:
        """
        groups: one tuple per prompt, from the widest group to the narrowest, for example (question, backbone). Prompts
        with the same first keys start with the same text, which is found here and read once.
        """
        if not prompts:
            return []
        groups = groups if groups is not None else [()] * len(prompts)
        cut = self._shared(prompts, groups)
        replies: List[Optional[Reply]] = [None] * len(prompts)
        todo = list(self._batches(prompts, groups, cut, max_new))
        while todo:
            ids = todo.pop(0)
            levels, read = self._levels(ids, prompts, groups, cut)
            try:
                out = self._run(levels, max_new, stops or [], temperature)
            except torch.cuda.OutOfMemoryError:
                if len(ids) == 1:
                    raise
                out = None
            if out is None:                                  # outside the `except`, which would keep the failed tensors alive
                torch.cuda.empty_cache()
                todo[:0] = [ids[:len(ids) // 2], ids[len(ids) // 2:]]
                self.shrink *= 0.9
                self.read_budget, self.keep_budget = int(self.read_budget * 0.9), int(self.keep_budget * 0.9)
                print(f"[engine] out of memory with {len(ids)} prompts, split in two", flush=True)
                continue
            for i, r, (text, stop, made) in zip(ids, read, out):
                replies[i] = Reply(text, stop, made, len(prompts[i]), r)
        return replies


def benchmark(engine: BatchEngine, name: str, prompts, groups, **kw) -> List[Reply]:
    t = time.time()
    out = engine.generate(prompts, groups, **kw)
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    sec = time.time() - t
    read, made, asked = sum(r.read_tokens for r in out), sum(r.new_tokens for r in out), sum(r.prompt_tokens for r in out)
    peak = f", peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB" if engine.device.type == "cuda" else ""
    print(f"[engine] {name}: {len(out)} calls {sec:.1f}s = {sec / len(out):.3f} s/call | {asked / len(out):.0f} prompt tokens, "
          f"{100 * (1 - read / asked):.0f}% shared | {read / sec:.0f} read/s, {made / sec:.0f} written/s{peak}", flush=True)
    return out
