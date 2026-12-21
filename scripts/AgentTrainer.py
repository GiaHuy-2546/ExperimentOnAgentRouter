import os, re, json, time, glob, argparse, math, random, asyncio
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from collections import defaultdict, Counter

import threading

from torch_geometric.data import HeteroData

# Optional Together presence check (not required when using OpenAI-compatible/vLLM endpoint)
try:
    from together import Together as _Check  # noqa: F401
except ImportError:
    _Check = None

from agentrouter_train import OpenAILLM
from agentrouter_train import RouterGNN
from agentrouter_train import load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks
from agentrouter_train import canon_for_match, exact_match, f1_score



# -----------------------
# Trainer
# -----------------------
class Trainer:
    def __init__(self, args):
        self.args = args
        # device
        if torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        # hard override if user set --device
        if args.device == "cpu":
            self.device = "cpu"
        elif args.device == "mps":
            self.device = "mps"
        elif args.device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        # default to CPU if not available
        if self.device != "cuda":
            self.device = self.device
        print(f"[Router] Using device: {self.device}")

        # Agent overrides (role/prompt/backbone/model)
        self.agents_override: Dict[str, Dict[str, str]] = {}
        if getattr(args, "agents_cfg", ""):
            with open(args.agents_cfg, "r", encoding="utf-8") as f:
                arr = json.load(f)
            for a in arr if isinstance(arr, list) else []:
                aid = a.get("id")
                if isinstance(aid, str) and aid.strip():
                    self.agents_override[aid] = {
                        "role":        a.get("role", aid),
                        "prompt":      a.get("prompt", ""),
                        "backbone_id": a.get("backbone_id", ""),
                        "model":       a.get("model", ""),  # optional: explicit Together/OpenAI model
                    }
            print(f"[Trainer] Loaded agents override from {args.agents_cfg}: {len(self.agents_override)} entries")

        # ==== fixed vocab discovery (4 backbones, 6 roles) ====
        def _norm(s: str) -> str:
            s = (s or "").strip().lower()
            s = re.sub(r"[\s\-]+", "_", s)
            return s

        roles, bbs = set(), set()
        for aid, cfg in self.agents_override.items():
            m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(aid))
            if m:
                bbs.add(_norm(m.group(1)))
                roles.add(_norm(m.group(2)))

        self.bb_vocab = sorted(list(bbs))
        self.role_vocab = sorted(list(roles))

        if len(self.bb_vocab) != 4 or len(self.role_vocab) != 6:
            raise ValueError(
                f"[Vocab] Expect 4 backbones & 6 roles, but got "
                f"{len(self.bb_vocab)} backbones={self.bb_vocab}, "
                f"{len(self.role_vocab)} roles={self.role_vocab}. "
                f"Please fix prompts/roles.json so the unique normalized values are exactly 4 & 6."
            )
        print(f"[Vocab] backbones={self.bb_vocab} (#4), roles={self.role_vocab} (#6)")

        if self.device == "mps":
            torch.set_default_dtype(torch.float32)

        # Load dataset
        self.graphs: List[HeteroData] = load_pyg(args.pt_path)
        if not self.graphs:
            raise RuntimeError(f"No graphs loaded from {args.pt_path}")

        # metadata from all graphs
        self.metadata = self._infer_metadata(self.graphs)

        # Model
        in_dim = int(self.graphs[0]["question"].x.size(-1))
        self.model = RouterGNN(
            in_dim=in_dim,
            hid_dim=args.hid_dim,
            num_layers=args.layers,
            metadata=self.metadata,
            dropout=0.2,
            num_backbones=4,
            num_roles=6,
            bb_vocab=self.bb_vocab,
            role_vocab=self.role_vocab,
            type_label_smoothing=args.type_label_smoothing,
            use_instance_norm=bool(args.use_instance_norm),
            # 新增两行 ↓
            dataset_name=args.dataset,
        ).to(self.device)


        # Print type vocab info if available
        if hasattr(self.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(self.model._type_vocab_list)} classes: {self.model._type_vocab_list}")

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=1e-4)

        # LLM client (Together-backed wrapper; class name kept for compatibility)
        self.llm = OpenAILLM(
            model=args.llm_model,  # default/backup Together model
            temperature=args.llm_temp,
            max_tokens=args.llm_max_tokens,
            log_dir=os.path.join(args.out_dir, "llm_logs"),
            stream=False,
            max_workers=int(getattr(args, "llm_workers_train", 8)),  # pass concurrency
        )
        self.use_llm = bool(args.use_llm) and self.llm.available()

        # Register per-agent prompts/backbones/models to LLM for routing
        self.llm.set_agents(self.agents_override)

        # Cache / logs
        os.makedirs(args.out_dir, exist_ok=True)
        custom_cache = str(getattr(args, "cache_path", "") or "").strip()
        self.cache_path = custom_cache if custom_cache else os.path.join(args.out_dir, "agent_answers_cache.jsonl")
        self.correct_log = os.path.join(args.out_dir, "correct_train.jsonl")
        self.incorrect_log = os.path.join(args.out_dir, "incorrect_train.jsonl")
        self.val_correct_log = os.path.join(args.out_dir, "correct_val.jsonl")
        self.val_incorrect_log = os.path.join(args.out_dir, "incorrect_val.jsonl")
        self.test_correct_log = os.path.join(args.out_dir, "correct_test.jsonl")
        self.test_incorrect_log = os.path.join(args.out_dir, "incorrect_test.jsonl")
        self.debug_log = os.path.join(args.out_dir, "debug_train.logl")

        # load cache into memory map
        self.cache: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        key = f"{rec['qid_md5']}::{rec['agent_id']}"
                        self.cache[key] = rec
                    except Exception:
                        continue

        print("[Router] args.use_llm=", bool(self.args.use_llm))
        import os as _os
        print("[Router] TOGETHER_API_KEY set:", bool(_os.environ.get("TOGETHER_API_KEY")))
        print("[Router] llm.available() ->", self.llm.available())
        print("[Router] FINAL self.use_llm =", self.use_llm)
        print("[Router] Cache file:", self.cache_path, "exists=", os.path.exists(self.cache_path))

        self.cache_lock = threading.Lock()  # protect cache writes & file appends

    def _infer_metadata(self, graphs: List[HeteroData]):
        node_types, edge_types = set(), set()
        for g in graphs:
            node_types.update(g.node_types)
            edge_types.update(g.edge_types)
        return list(node_types), list(edge_types)

    @staticmethod
    def _qid_md5(question_text: str) -> str:
        import hashlib
        return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]

    def _get_graph_json(self, json_dir: str, q_text: str) -> Optional[Dict[str, Any]]:
        path = find_json_by_question(json_dir, q_text)
        return read_json(path) if path else None

    def _write_jsonl(self, path: str, obj: Dict[str, Any]):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _agent_list(self, data: HeteroData) -> List[str]:
        return [str(x) for x in (getattr(data, "agent_names", []) or [])]

    # -------- aggregation & targets --------
    _INVALID_VOTE_ANSWERS = {"", "no answer", "unanswerable"}

    def _aggregate_answers(self, agent_answers: Dict[str, str], probs: Dict[str, float]) -> str:
        """
        Weighted voting by agent probability over canonicalized answers.
        Excludes system error/fallback placeholders ('No answer', 'unanswerable').
        Returns the most frequent raw answer of the winning bucket.
        """
        buckets = defaultdict(float)
        raw_map = defaultdict(list)
        for ag, ans in agent_answers.items():
            if not isinstance(ans, str) or not ans.strip():
                continue
            key = canon_for_match(ans)
            if key in self._INVALID_VOTE_ANSWERS:
                continue
            buckets[key] += float(probs.get(ag, 0.0))
            raw_map[key].append(ans)

        if not buckets:
            return ""

        best_key = max(buckets.items(), key=lambda x: x[1])[0]
        counter = Counter(raw_map[best_key])
        return counter.most_common(1)[0][0]

    def _soft_targets_from_f1(self, per_agent_f1: Dict[str, float], tau: float = 0.7, eps: float = 1e-3):
        names = list(per_agent_f1.keys())
        vals = torch.tensor([per_agent_f1[n] for n in names], dtype=torch.float)
        if torch.all(vals <= 0):
            p = torch.ones_like(vals) / max(len(vals), 1)
        else:
            p = torch.softmax(vals / max(tau, 1e-6), dim=0)
        p = (1 - eps) * p + eps / max(len(vals), 1)
        return names, p

    def _entropy_over_backbones(self, probs: torch.Tensor, agent_names: List[str]) -> torch.Tensor:
        """
        Backbone mass entropy:
          - Sum probabilities over agents sharing the same BACKBONE
          - Normalize to a distribution over backbones
          - Return entropy H
        """
        groups = defaultdict(list)
        for i, name in enumerate(agent_names):
            m = re.match(r"^BACKBONE::(.+?)::AGENT::", name or "")
            bb = m.group(1) if m else "<UNK_BB>"
            groups[bb].append(i)

        device = probs.device
        masses = []
        for idxs in groups.values():
            masses.append(probs[idxs].sum())

        if not masses:
            return torch.zeros((), dtype=probs.dtype, device=device)

        masses = torch.stack(masses)                 # [B]
        q = masses / (masses.sum() + 1e-9)          # backbone distribution
        H = -(q * (q + 1e-9).log()).sum()           # entropy
        return H

    def _entropy_tensor(self, p: torch.Tensor) -> float:
        q = p / (p.sum() + 1e-9)
        return float((-(q * (q + 1e-9).log()).sum()).detach().cpu())

    # =========================
    # LLM answering with asyncio
    # =========================
    def _prepare_agent_job(self, graph_json: Dict[str, Any], agent_id: str,
                           question: str) -> Optional[Dict[str, Any]]:
        """
        Build a job for self.llm.answer_async; return None if required info is missing.
        """
        ctx = truncate(graph_json.get("context", ""))

        # role/prompt
        if agent_id in self.agents_override:
            ov = self.agents_override[agent_id]
            role   = ov.get("role", agent_id)
            prompt = ov.get("prompt", "")
        else:
            role, prompt = agent_id, ""
            for a in graph_json.get("agents", []):
                if a.get("id") == agent_id:
                    role   = a.get("role", agent_id)
                    prompt = a.get("prompt", "")
                    break

        ent_block, rel_block = subgraph_blocks(graph_json, agent_id)

        return {
            "agent_id": agent_id,
            "agent_role": role,
            "agent_prompt": prompt,
            "question": question,
            "context": ctx,
            "entity_block": ent_block,
            "relation_block": rel_block,
            "max_answer_words": 20,
        }

    async def _answers_for_agents_async(self,
                                        graph_json: Dict[str, Any],
                                        agent_names: List[str],
                                        question: str,
                                        q_md5: str,
                                        allow_new_llm: bool = True) -> Dict[str, str]:
        """
        Asynchronously get answers from agents in batch:
        - use cache first
        - for cache misses, build jobs and call llm.answer_batch_async
        - write results back to cache after completion
        """
        out: Dict[str, str] = {}

        # 1) cache hits
        to_query: List[str] = []
        for ag in agent_names:
            ck = f"{q_md5}::{ag}"
            if ck in self.cache:
                out[ag] = self.cache[ck].get("answer", "")
            else:
                to_query.append(ag)

        # 2) if new LLM calls are not allowed or LLM is disabled, mark remaining as unanswerable and return
        if (not allow_new_llm) or (not self.use_llm) or (len(to_query) == 0):
            for ag in to_query:
                out[ag] = "unanswerable"
            return out

        # 3) build jobs
        jobs: List[Dict[str, Any]] = []
        job_agents: List[str] = []
        for ag in to_query:
            job = self._prepare_agent_job(graph_json, ag, question)
            if job is not None:
                jobs.append(job)
                job_agents.append(ag)

        # 4) concurrent call
        if jobs:
            answers = await self.llm.answer_batch_async(
                jobs,
                concurrency=int(getattr(self.args, "llm_workers_train", 8))
            )
            # 5) fill results and write to cache
            for ag, ans in zip(job_agents, answers):
                out[ag] = ans
                rec = {"qid_md5": q_md5, "agent_id": ag, "answer": ans}
                with self.cache_lock:
                    self.cache[f"{q_md5}::{ag}"] = rec
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # optional: global throttling (as needed)
            delay = float(getattr(self.args, "llm_delay", 0.0))
            if delay > 0:
                await asyncio.sleep(delay)

        return out

    def _needs_graph_json(self, agent_names: List[str], q_md5: str, allow_new_llm: bool) -> bool:
        if (not allow_new_llm) or (not self.use_llm):
            return False
        return any(f"{q_md5}::{ag}" not in self.cache for ag in agent_names)

    def _answers_for_agents_parallel(self, *args, **kwargs) -> Dict[str, str]:
        """
        Adapter for the old name: internally uses the asyncio version.
        """
        return asyncio.run(self._answers_for_agents_async(*args, **kwargs))

   # -------- Train one pass (KL: main + type) --------
    def train(self, graphs: List[HeteroData], json_dir: str):
        """
        Training uses the sum of two KL divergences:
        loss = KL( softmax(logits)      || target )
            + KL( softmax(task_logits) || target )   # task_logits is p(agent | question_type)
        No other regularizers/auxiliary losses are used.
        """
        self.model.train()
        total_loss = 0.0
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        order = list(range(len(graphs)))
        if getattr(self.args, "shuffle", False):
            random.shuffle(order)

        pbar = tqdm(order, desc="Train")
        for idx in pbar:
            data = graphs[idx].to(self.device)

            # forward
            out = self.model(data)
            if isinstance(out, dict):
                logits = out["logits"]                     # [A]
                task_logits = out.get("task_logits", None) # [A] or None
            else:
                logits = out
                task_logits = None

            probs_main = F.softmax(logits, dim=-1)         # [A]

            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."

            q_text = getattr(data, "question_text", None)
            gold   = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5  = self._qid_md5(q_text)

            gjson = None
            if self._needs_graph_json(agent_names, q_md5, allow_new_llm=True):
                gjson = self._get_graph_json(json_dir, q_text)
                if gjson is None:
                    continue

            # get all agents' answers -> build soft targets
            agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=True
            )

            per_agent_f1 = {ag: f1_score(agent_answers.get(ag, ""), gold) for ag in agent_names}
            names, target = self._soft_targets_from_f1(
                per_agent_f1,
                tau=getattr(self.args, "target_tau", 0.25),
                eps=getattr(self.args, "label_smooth", 1e-3),
            )

            # align target to current
            name2i = {n: i for i, n in enumerate(names)}
            tgt = torch.zeros_like(probs_main)
            for i, ag in enumerate(agent_names):
                if ag in name2i:
                    tgt[i] = target[name2i[ag]]
                else:
                    tgt[i] = 0.0
            tgt = tgt / (tgt.sum() + 1e-9)

            # KL(main)
            loss_main = F.kl_div(torch.log(probs_main + 1e-9), tgt, reduction="batchmean")

            if isinstance(task_logits, torch.Tensor) and task_logits.shape == logits.shape:
                probs_type = F.softmax(task_logits, dim=-1)
                loss_type = F.kl_div(torch.log(probs_type + 1e-9), tgt, reduction="batchmean")
            else:
                loss_type = torch.tensor(0.0, device=logits.device)

            loss = loss_main + loss_type

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

            total_loss += float(loss.detach().cpu())

            probs_map = {ag: float(probs_main[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            final_pred = self._aggregate_answers(agent_answers, probs_map)
            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            pbar.set_postfix(
                loss=f"{total_loss/max(n_eval,1):.4f}",
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
            )

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "agent_probs": probs_map,
                "per_agent_answers": agent_answers,
                "per_agent_f1": per_agent_f1,
            }
            if em == 1:
                self._write_jsonl(self.correct_log, record)
            else:
                self._write_jsonl(self.incorrect_log, record)

        avg_loss = total_loss / max(n_eval, 1)
        avg_em   = total_em / max(n_eval, 1)
        avg_f1   = total_f1 / max(n_eval, 1)
        print(f"[Train/Epoch Summary] loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")
        return avg_loss, avg_em, avg_f1



    # -------- Evaluation (val/test) — stable top-k + get-all-then-subset --------
    @torch.no_grad()
    def evaluate(self, graphs: List[HeteroData], json_dir: str,
                 split_name: str = "val", allow_new_llm: bool = True):
        """
        评估阶段：
          1) 先获取所有 agent 的回答（用缓存；allow_new_llm=False 时不会新增调用）
          2) 使用稳定的 top-k 选择（按 (-prob, index) 排序，确定性 tie-break）
          3) 仅用 top-k 的答案 + 概率做聚合得到最终预测
        """
        self.model.eval()
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        if split_name == "val":
            ok_log, bad_log = self.val_correct_log, self.val_incorrect_log
        elif split_name == "test":
            ok_log, bad_log = self.test_correct_log, self.test_incorrect_log
        else:
            ok_log = os.path.join(self.args.out_dir, f"correct_{split_name}.jsonl")
            bad_log = os.path.join(self.args.out_dir, f"incorrect_{split_name}.jsonl")

        for p in [ok_log, bad_log]:
            if os.path.exists(p):
                os.remove(p)

        pbar = tqdm(range(len(graphs)), desc=f"Evaluate[{split_name}]")
        for idx in pbar:
            data = graphs[idx].to(self.device)

            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out  # [A]
            probs  = F.softmax(logits, dim=-1)
            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."

            q_text = getattr(data, "question_text", None)
            gold   = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5  = self._qid_md5(q_text)

            gjson = None
            if self._needs_graph_json(agent_names, q_md5, allow_new_llm=allow_new_llm):
                gjson = self._get_graph_json(json_dir, q_text)
                if gjson is None:
                    continue

            all_agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=allow_new_llm
            )

            A = len(agent_names)
            k_cfg = getattr(self.args, "topk_eval", None)
            k = A if (k_cfg is None or int(k_cfg) <= 0 or int(k_cfg) > A) else int(k_cfg)
            order_idx = sorted(range(A), key=lambda i: (-float(probs[i]), i))
            sel_idx = order_idx[:k]
            sel_agents = [agent_names[i] for i in sel_idx]

            probs_all  = {ag: float(probs[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            probs_topk = {ag: probs_all[ag] for ag in sel_agents}
            agent_answers_topk = {ag: all_agent_answers.get(ag, "") for ag in sel_agents}

            final_pred = self._aggregate_answers(agent_answers_topk, probs_topk)

            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            pbar.set_postfix(
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
                topk=k,
            )

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "topk": k,
                "selected_agents": sel_agents,
                "agent_probs_topk": probs_topk,
                "per_agent_answers_topk": agent_answers_topk
            }
            if em == 1:
                self._write_jsonl(ok_log, record)
            else:
                self._write_jsonl(bad_log, record)

        avg_em = total_em / max(n_eval, 1)
        avg_f1 = total_f1 / max(n_eval, 1)
        print(f"[Eval/{split_name}] EM={avg_em:.3f} F1={avg_f1:.3f} topk={getattr(self.args, 'topk_eval', 0)}")
        return avg_em, avg_f1

    @torch.no_grad()
    def evaluate_topk_sweep(
        self,
        graphs: List[HeteroData],
        json_dir: str,
        ks: List[int],
        split_name: str = "test",
        allow_new_llm: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Single-pass evaluation across all k in `ks` plus per-agent metrics.
        Avoids 24x redundant GNN forward passes and disk I/O during --eval_only.
        """
        self.model.eval()
        cached_rows: List[Dict[str, Any]] = []
        sums_em = Counter()
        sums_f1 = Counter()
        agent_order: List[str] = []

        for idx in tqdm(range(len(graphs)), desc=f"ForwardOnce[{split_name}]"):
            data = graphs[idx].to(self.device)
            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out
            probs = F.softmax(logits, dim=-1).detach().cpu().tolist()
            agent_names = self._agent_list(data)
            assert len(agent_names) == len(probs), "Agent names mismatch with logits size."
            if not agent_order:
                agent_order = list(agent_names)

            q_text = getattr(data, "question_text", None)
            gold = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5 = self._qid_md5(q_text)

            gjson = None
            if self._needs_graph_json(agent_names, q_md5, allow_new_llm=allow_new_llm):
                gjson = self._get_graph_json(json_dir, q_text)
                if gjson is None:
                    continue

            all_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=allow_new_llm
            )
            for ag in agent_names:
                ans = all_answers.get(ag, "")
                sums_em[ag] += exact_match(ans, gold)
                sums_f1[ag] += f1_score(ans, gold)

            order_idx = sorted(range(len(agent_names)), key=lambda i: (-float(probs[i]), i))
            cached_rows.append({
                "gold": gold,
                "agent_names": agent_names,
                "probs": probs,
                "order_idx": order_idx,
                "answers": all_answers,
            })

        n_eval = len(cached_rows)
        denom = max(n_eval, 1)
        sweep_records: List[Dict[str, Any]] = []
        for k_req in ks:
            total_em, total_f1 = 0.0, 0.0
            freq = Counter()
            for row in cached_rows:
                agent_names = row["agent_names"]
                A = len(agent_names)
                k = A if (k_req <= 0 or k_req > A) else int(k_req)
                sel_idx = row["order_idx"][:k]
                sel_agents = [agent_names[i] for i in sel_idx]
                for ag in sel_agents:
                    freq[ag] += 1
                probs_topk = {agent_names[i]: float(row["probs"][i]) for i in sel_idx}
                ans_topk = {ag: row["answers"].get(ag, "") for ag in sel_agents}
                pred = self._aggregate_answers(ans_topk, probs_topk)
                total_em += exact_match(pred, row["gold"])
                total_f1 += f1_score(pred, row["gold"])

            ordered_agents = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
            sweep_records.append({
                "split": split_name,
                "topk": int(k_req),
                "EM": total_em / denom,
                "F1": total_f1 / denom,
                "agents": [a for a, _ in ordered_agents[: int(k_req)]],
            })

        per_agent_metrics: List[Dict[str, Any]] = []
        for ag in (agent_order or list(sums_em.keys())):
            per_agent_metrics.append({
                "agent_id": ag,
                "EM": round((sums_em[ag] / denom) * 100.0 + 1e-12, 2),
                "F1": round((sums_f1[ag] / denom) * 100.0 + 1e-12, 2),
            })

        return sweep_records, per_agent_metrics