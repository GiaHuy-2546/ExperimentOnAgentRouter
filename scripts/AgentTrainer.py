import os, re, json, time, glob, argparse, math, random, asyncio
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from collections import defaultdict, Counter
import threading

from torch_geometric.data import HeteroData

try:
    from together import Together as _Check  # noqa: F401
except ImportError:
    _Check = None

from agentrouter_train import (
    OpenAILLM,
    RouterGNN,
    build_router_model,
    load_pyg,
    find_json_by_question,
    read_json,
    truncate,
    subgraph_blocks,
    canon_for_match,
    exact_match,
    f1_score,
    INVALID_VOTE_ANSWERS,
    DEFAULT_GRAPH_LLM24_SEC,
    DEFAULT_GRAPH_ZEROLLM_SEC,
    parse_backbone_costs,
    parse_strategy_costs,
    normalized_agent_cost_vector,
    query_latency_fraction,
    query_latency_sec,
    estimate_query_tokens,
    pool_vram_gb,
    build_active_agent_mask,
    parse_backbone_role,
    aggregate_answers_exact,
    aggregate_answers_mbr,
    select_agents_diverse_order,
    select_agents_adaptive_top_p,
    select_agents_entropy_gated,
    select_agents_cascade_early_exit,
)


def load_pyg_multi(pt_spec: str) -> List[HeteroData]:
    """Load one or comma-separated multiple .pt graph files (supports Joint EN / Bilingual training)."""
    paths = [p.strip() for p in str(pt_spec or "").split(",") if p.strip()]
    out: List[HeteroData] = []
    for p in paths:
        out.extend(load_pyg(p))
    return out


class Trainer:
    def __init__(self, args):
        self.args = args
        if torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        if args.device == "cpu":
            self.device = "cpu"
        elif args.device == "mps":
            self.device = "mps"
        elif args.device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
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
                        "role": a.get("role", aid),
                        "prompt": a.get("prompt", ""),
                        "backbone_id": a.get("backbone_id", ""),
                        "model": a.get("model", ""),
                    }
            print(f"[Trainer] Loaded agents override from {args.agents_cfg}: {len(self.agents_override)} entries")

        def _norm(s: str) -> str:
            s = (s or "").strip().lower()
            s = re.sub(r"[\s\-]+", "_", s)
            return s

        roles, bbs = set(), set()
        for aid in self.agents_override.keys():
            m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(aid))
            if m:
                bbs.add(_norm(m.group(1)))
                roles.add(_norm(m.group(2)))

        self.bb_vocab = sorted(list(bbs))
        self.role_vocab = sorted(list(roles))

        if len(self.bb_vocab) != 4 or len(self.role_vocab) != 6:
            raise ValueError(
                f"[Vocab] Expect 4 backbones & 6 roles, got "
                f"{len(self.bb_vocab)} backbones={self.bb_vocab}, {len(self.role_vocab)} roles={self.role_vocab}."
            )
        print(f"[Vocab] backbones={self.bb_vocab} (#4), roles={self.role_vocab} (#6)")

        if self.device == "mps":
            torch.set_default_dtype(torch.float32)

        # Load train graphs (supports comma-separated multi-dataset paths for H7)
        self.graphs: List[HeteroData] = load_pyg_multi(args.pt_path)
        if not self.graphs:
            raise RuntimeError(f"No graphs loaded from {args.pt_path}")

        self.metadata = self._infer_metadata(self.graphs)
        self.allowed_edge_types = set(self.metadata[1])

        in_dim = int(self.graphs[0]["question"].x.size(-1))
        struct_feat_dim = 0
        if bool(getattr(args, "use_struct_feat", 0)):
            sf = getattr(self.graphs[0]["entity"], "struct_feat", None)
            if sf is not None:
                struct_feat_dim = int(sf.size(-1))

        arch = str(getattr(args, "arch", "router_gnn") or "router_gnn").strip().lower()
        self.model_cfg = {
            "arch": arch,
            "in_dim": in_dim,
            "hid_dim": int(args.hid_dim),
            "num_layers": int(args.layers),
            "metadata": self.metadata,
            "dropout": float(getattr(args, "dropout", 0.2)),
            "num_backbones": 4,
            "num_roles": 6,
            "bb_vocab": self.bb_vocab,
            "role_vocab": self.role_vocab,
            "type_label_smoothing": float(args.type_label_smoothing),
            "use_instance_norm": bool(args.use_instance_norm),
            "dataset_name": args.dataset,
            "struct_feat_dim": struct_feat_dim,
            "factorized": bool(getattr(args, "factorized", 0)),
            "online_type": bool(getattr(args, "online_type", 0)),
            "learnable_temp": bool(getattr(args, "learnable_temp", 0)),
            "use_residual": bool(getattr(args, "use_residual", 0)),
        }
        self.model = build_router_model(**self.model_cfg).to(self.device)
        print(
            f"[Model] arch={arch} | in_dim={in_dim} | hid={args.hid_dim} | layers={args.layers} "
            f"| struct={struct_feat_dim} | factorized={self.model_cfg['factorized']} "
            f"| online_type={self.model_cfg['online_type']} | learnable_temp={self.model_cfg['learnable_temp']} "
            f"| residual={self.model_cfg['use_residual']}"
        )

        if hasattr(self.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(self.model._type_vocab_list)} classes: {self.model._type_vocab_list}")

        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=float(getattr(args, "weight_decay", 1e-4)),
        )
        self.scheduler = None
        if bool(getattr(args, "cosine_lr", 0)) and int(getattr(args, "epochs", 1)) > 1:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=int(args.epochs), eta_min=args.lr * 0.05
            )

        # Cost vector (real measured latencies from Session 1) & optional 2D strategy multipliers
        self.raw_bb_costs = parse_backbone_costs(str(getattr(args, "backbone_costs", "") or ""))
        self.use_strategy_cost = bool(getattr(args, "use_strategy_cost", 0))
        self.strategy_mults = parse_strategy_costs(str(getattr(args, "strategy_costs", "") or ""))
        self.graph_build_sec_override = float(getattr(args, "graph_build_sec", -1.0))

        # Pool pruning controls (implemented via logit/target/selection masking for full ckpt compat)
        ex_bb_raw = str(getattr(args, "exclude_backbones", "") or "")
        ex_ro_raw = str(getattr(args, "exclude_roles", "") or "")
        self.exclude_backbones = [x.strip() for x in ex_bb_raw.split(",") if x.strip()]
        self.exclude_roles = [x.strip() for x in ex_ro_raw.split(",") if x.strip()]
        self.allowed_agents: Optional[List[str]] = None
        allow_file = str(getattr(args, "allowed_agents_file", "") or "").strip()
        if allow_file:
            with open(allow_file, "r", encoding="utf-8") as af:
                loaded_allow = json.load(af)
            if isinstance(loaded_allow, dict):
                loaded_allow = loaded_allow.get("agents") or loaded_allow.get("selected_agents") or []
            if not isinstance(loaded_allow, list):
                raise ValueError(f"allowed_agents_file must contain a JSON list of agent IDs: {allow_file}")
            self.allowed_agents = [str(x).strip() for x in loaded_allow if str(x).strip()]
        if self.exclude_backbones or self.exclude_roles or (self.allowed_agents is not None):
            print(
                f"[PoolPrune] exclude_bb={self.exclude_backbones} | exclude_roles={self.exclude_roles} "
                f"| allowed_agents={len(self.allowed_agents) if self.allowed_agents is not None else 'all'}"
            )
        if self.use_strategy_cost:
            print(f"[Cost2D] Enabled strategy cost multipliers: {self.strategy_mults}")

        # Optional semantic embedder for Hybrid MBR (`--agg_mode mbr_hybrid`)
        self._mbr_embedder = None
        self._mbr_vec_cache: Dict[str, Any] = {}

        # LLM client
        self.llm = OpenAILLM(
            model=args.llm_model,
            temperature=args.llm_temp,
            max_tokens=args.llm_max_tokens,
            log_dir=os.path.join(args.out_dir, "llm_logs"),
            stream=False,
            max_workers=int(getattr(args, "llm_workers_train", 8)),
            lang=str(getattr(args, "lang", "en") or "en"),
        )
        self.use_llm = bool(args.use_llm) and self.llm.available()
        self.llm.set_agents(self.agents_override)

        # Cache / logs (supports comma-separated cache files for multi-dataset training/eval)
        os.makedirs(args.out_dir, exist_ok=True)
        custom_cache = str(getattr(args, "cache_path", "") or "").strip()
        cache_paths = [p.strip() for p in custom_cache.split(",") if p.strip()] if custom_cache else [
            os.path.join(args.out_dir, "agent_answers_cache.jsonl")
        ]
        self.cache_path = cache_paths[0]
        self.correct_log = os.path.join(args.out_dir, "correct_train.jsonl")
        self.incorrect_log = os.path.join(args.out_dir, "incorrect_train.jsonl")
        self.val_correct_log = os.path.join(args.out_dir, "correct_val.jsonl")
        self.val_incorrect_log = os.path.join(args.out_dir, "incorrect_val.jsonl")
        self.test_correct_log = os.path.join(args.out_dir, "correct_test.jsonl")
        self.test_incorrect_log = os.path.join(args.out_dir, "incorrect_test.jsonl")
        self.debug_log = os.path.join(args.out_dir, "debug_train.logl")

        self.cache: Dict[str, Dict[str, Any]] = {}
        for cp in cache_paths:
            if os.path.exists(cp):
                with open(cp, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            key = f"{rec['qid_md5']}::{rec['agent_id']}"
                            self.cache[key] = rec
                        except Exception:
                            continue

        print(f"[Router] device={self.device} | use_llm={self.use_llm} | caches={cache_paths} (loaded={len(self.cache)})")
        self.cache_lock = threading.Lock()
        self.last_expected_f1: float = 0.0

    def _infer_metadata(self, graphs: List[HeteroData]):
        node_types, edge_types = set(), set()
        for g in graphs:
            node_types.update(g.node_types)
            edge_types.update(g.edge_types)
        return sorted(list(node_types)), sorted(list(edge_types))

    def _sanitize_graph_for_model(self, data: HeteroData, strip_qtype: bool = False) -> HeteroData:
        """
        Safely adapt a HeteroData graph for cross-dataset / cross-lingual inference:
        - Drops any edge types absent from checkpoint metadata
        - Optionally strips `question_type` (to verify zero oracle dependency)
        """
        need_clone = strip_qtype or any(et not in self.allowed_edge_types for et in data.edge_types)
        if not need_clone:
            return data.to(self.device)
        d = data.clone()
        for et in list(d.edge_types):
            if et not in self.allowed_edge_types:
                del d[et]
        if strip_qtype and hasattr(d, "question_type"):
            d.question_type = None
        return d.to(self.device)

    @staticmethod
    def _qid_md5(question_text: str) -> str:
        import hashlib
        return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]

    def _get_graph_json(self, json_dir: str, q_text: str) -> Optional[Dict[str, Any]]:
        for jd in [x.strip() for x in str(json_dir or "").split(",") if x.strip()]:
            path = find_json_by_question(jd, q_text)
            if path:
                return read_json(path)
        return None

    def _write_jsonl(self, path: str, obj: Dict[str, Any]):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _agent_list(self, data: HeteroData) -> List[str]:
        return [str(x) for x in (getattr(data, "agent_names", []) or [])]

    def _ensure_mbr_vecs(self, answers_iter) -> Optional[Dict[str, Any]]:
        agg_mode = str(getattr(self.args, "agg_mode", "exact") or "exact").lower()
        beta_sem = float(getattr(self.args, "mbr_beta", 0.3))
        if agg_mode != "mbr_hybrid" or beta_sem <= 0.0:
            return None
        if self._mbr_embedder is None:
            from graph_build.embedders import HFBertEmbedder
            mname = str(getattr(self.args, "mbr_embed_model", "intfloat/multilingual-e5-base"))
            self._mbr_embedder = HFBertEmbedder(model_name=mname, pooling="mean", max_length=64, batch_size=128, device=self.device)
        needed = []
        for a in answers_iter:
            k = canon_for_match(a)
            if k and k not in INVALID_VOTE_ANSWERS and k not in self._mbr_vec_cache:
                needed.append(k)
        needed = list(dict.fromkeys(needed))
        if needed:
            vecs = self._mbr_embedder.encode(needed, normalize_embeddings=True, role="passage")
            for k, v in zip(needed, vecs):
                self._mbr_vec_cache[k] = v
        return self._mbr_vec_cache

    # -------- aggregation & targets --------
    _INVALID_VOTE_ANSWERS = INVALID_VOTE_ANSWERS

    def _aggregate_answers(
        self,
        agent_answers: Dict[str, str],
        probs: Dict[str, float],
        agg_mode: Optional[str] = None,
    ) -> str:
        mode = (agg_mode or getattr(self.args, "agg_mode", "exact") or "exact").strip().lower()
        if mode == "exact":
            return aggregate_answers_exact(agent_answers, probs)
        sem_vecs = self._ensure_mbr_vecs(agent_answers.values()) if mode == "mbr_hybrid" else None
        beta_sem = float(getattr(self.args, "mbr_beta", 0.3)) if mode == "mbr_hybrid" else 0.0
        return aggregate_answers_mbr(
            agent_answers,
            probs,
            sem_vecs=sem_vecs,
            beta_sem=beta_sem,
            exact_bonus=float(getattr(self.args, "mbr_exact_bonus", 0.12)),
            len_penalty=float(getattr(self.args, "mbr_len_penalty", 0.02)),
        )

    def _soft_targets_from_f1(self, per_agent_f1: Dict[str, float], tau: float = 0.25, eps: float = 1e-3):
        names = list(per_agent_f1.keys())
        vals = torch.tensor([per_agent_f1[n] for n in names], dtype=torch.float)
        if torch.all(vals <= 0):
            p = torch.ones_like(vals) / max(len(vals), 1)
        else:
            p = torch.softmax(vals / max(tau, 1e-6), dim=0)
        p = (1 - eps) * p + eps / max(len(vals), 1)
        return names, p

    def _active_mask(self, agent_names: List[str]) -> List[bool]:
        if not (self.exclude_backbones or self.exclude_roles or (self.allowed_agents is not None)):
            return [True] * len(agent_names)
        return build_active_agent_mask(
            agent_names,
            exclude_backbones=self.exclude_backbones,
            exclude_roles=self.exclude_roles,
            allowed_agents=self.allowed_agents,
        )

    def _resolve_graph_build_sec(self, graph_llm_calls: int) -> float:
        if self.graph_build_sec_override >= 0.0:
            return float(self.graph_build_sec_override)
        if int(graph_llm_calls) <= 0:
            return float(DEFAULT_GRAPH_ZEROLLM_SEC)
        ds = str(getattr(self.args, "dataset", "") or "").strip().lower()
        return float(DEFAULT_GRAPH_LLM24_SEC.get(ds, DEFAULT_GRAPH_LLM24_SEC["default"]))

    def _entropy_over_backbones(self, probs: torch.Tensor, agent_names: List[str]) -> torch.Tensor:
        groups = defaultdict(list)
        for i, name in enumerate(agent_names):
            bb, _ = parse_backbone_role(name)
            groups[bb].append(i)
        device = probs.device
        masses = []
        for idxs in groups.values():
            m = probs[idxs].sum()
            if float(m.detach().cpu()) > 1e-12:
                masses.append(m)
        if not masses:
            return torch.zeros((), dtype=probs.dtype, device=device)
        masses_t = torch.stack(masses)
        denom = masses_t.sum()
        if float(denom.detach().cpu()) <= 1e-12:
            return torch.zeros((), dtype=probs.dtype, device=device)
        q = masses_t / (denom + 1e-9)
        return -(q * (q + 1e-9).log()).sum()

    # =========================
    # LLM answering with asyncio
    # =========================
    def _prepare_agent_job(self, graph_json: Dict[str, Any], agent_id: str, question: str) -> Optional[Dict[str, Any]]:
        ctx = truncate(graph_json.get("context", ""))
        if agent_id in self.agents_override:
            ov = self.agents_override[agent_id]
            role = ov.get("role", agent_id)
            prompt = ov.get("prompt", "")
        else:
            role, prompt = agent_id, ""
            for a in graph_json.get("agents", []):
                if a.get("id") == agent_id:
                    role = a.get("role", agent_id)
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

    async def _answers_for_agents_async(
        self, graph_json: Dict[str, Any], agent_names: List[str], question: str, q_md5: str, allow_new_llm: bool = True
    ) -> Dict[str, str]:
        out: Dict[str, str] = {}
        to_query: List[str] = []
        for ag in agent_names:
            ck = f"{q_md5}::{ag}"
            if ck in self.cache:
                out[ag] = self.cache[ck].get("answer", "")
            else:
                to_query.append(ag)

        if (not allow_new_llm) or (not self.use_llm) or (len(to_query) == 0):
            for ag in to_query:
                out[ag] = "unanswerable"
            return out

        jobs, job_agents = [], []
        for ag in to_query:
            job = self._prepare_agent_job(graph_json, ag, question)
            if job is not None:
                jobs.append(job)
                job_agents.append(ag)

        if jobs:
            answers = await self.llm.answer_batch_async(
                jobs, concurrency=int(getattr(self.args, "llm_workers_train", 8))
            )
            for ag, ans in zip(job_agents, answers):
                out[ag] = ans
                rec = {"qid_md5": q_md5, "agent_id": ag, "answer": ans}
                with self.cache_lock:
                    self.cache[f"{q_md5}::{ag}"] = rec
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            delay = float(getattr(self.args, "llm_delay", 0.0))
            if delay > 0:
                await asyncio.sleep(delay)
        return out

    def _needs_graph_json(self, agent_names: List[str], q_md5: str, allow_new_llm: bool) -> bool:
        if (not allow_new_llm) or (not self.use_llm):
            return False
        return any(f"{q_md5}::{ag}" not in self.cache for ag in agent_names)

    def _answers_for_agents_parallel(self, *args, **kwargs) -> Dict[str, str]:
        return asyncio.run(self._answers_for_agents_async(*args, **kwargs))

    # -------- Train one epoch (supports Baseline exact mode & Phase 2 upgraded training) --------
    def train(self, graphs: List[HeteroData], json_dir: str):
        self.model.train()
        total_loss = 0.0
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        kl_red = str(getattr(self.args, "kl_reduction", "batchmean") or "batchmean").lower()
        use_disagree = bool(getattr(self.args, "disagreement_weight", 0))
        grad_accum = max(1, int(getattr(self.args, "grad_accum", 1)))
        lam_bb_ent = float(getattr(self.args, "backbone_entropy", 0.0))
        lam_type_ce = float(getattr(self.args, "lambda_type_ce", 0.0))
        lam_cost = float(getattr(self.args, "lambda_cost", 0.0))
        online_type = bool(getattr(self.args, "online_type", 0))
        tau_tgt = float(getattr(self.args, "target_tau", 0.25))
        eps_smooth = float(getattr(self.args, "label_smooth", 1e-3))

        order = list(range(len(graphs)))
        if getattr(self.args, "shuffle", False):
            random.shuffle(order)

        self.opt.zero_grad()
        accum_cnt = 0
        pbar = tqdm(order, desc="Train")
        for idx in pbar:
            data = self._sanitize_graph_for_model(graphs[idx], strip_qtype=False)
            out = self.model(data)
            if isinstance(out, dict):
                logits = out["logits"]
                task_logits = out.get("task_logits", None)
                type_pred_logits = out.get("type_pred_logits", None)
                type_id = out.get("type_id", None)
            else:
                logits = out
                task_logits, type_pred_logits, type_id = None, None, None

            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."
            active_mask = self._active_mask(agent_names)
            has_prune = not all(active_mask)
            if has_prune:
                mask_t = torch.tensor(active_mask, dtype=torch.bool, device=logits.device)
                logits = logits.masked_fill(~mask_t, -1e9)
                if isinstance(task_logits, torch.Tensor) and task_logits.shape == logits.shape:
                    task_logits = task_logits.masked_fill(~mask_t, -1e9)
            else:
                mask_t = None

            probs_main = F.softmax(logits, dim=-1)

            q_text = getattr(data, "question_text", None)
            gold = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5 = self._qid_md5(q_text)

            gjson = None
            if self._needs_graph_json(agent_names, q_md5, allow_new_llm=True):
                gjson = self._get_graph_json(json_dir, q_text)
                if gjson is None:
                    continue

            agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=True
            )
            per_agent_f1 = {ag: f1_score(agent_answers.get(ag, ""), gold) for ag in agent_names}
            active_f1_vals = [per_agent_f1[ag] for i, ag in enumerate(agent_names) if active_mask[i]]
            spread = (max(active_f1_vals) - min(active_f1_vals)) if active_f1_vals else 0.0

            # Disagreement-Weighted Supervision (Pillar 2): skip/zero KL on zero-variance samples
            if use_disagree:
                sample_w = 0.0 if spread < 1e-4 else max(0.25, float(spread))
            else:
                sample_w = 1.0

            names, target = self._soft_targets_from_f1(per_agent_f1, tau=tau_tgt, eps=eps_smooth)
            name2i = {n: i for i, n in enumerate(names)}
            tgt = torch.zeros_like(probs_main)
            for i, ag in enumerate(agent_names):
                if active_mask[i]:
                    tgt[i] = target[name2i[ag]] if ag in name2i else 0.0
            tgt = tgt / (tgt.sum() + 1e-9)

            if kl_red == "sum":
                loss_main = F.kl_div(F.log_softmax(logits, dim=-1), tgt, reduction="sum")
            else:
                loss_main = F.kl_div(torch.log(probs_main + 1e-9), tgt, reduction="batchmean")

            if isinstance(task_logits, torch.Tensor) and task_logits.shape == logits.shape:
                if kl_red == "sum":
                    loss_task_kl = F.kl_div(F.log_softmax(task_logits, dim=-1), tgt, reduction="sum")
                else:
                    probs_type = F.softmax(task_logits, dim=-1)
                    loss_task_kl = F.kl_div(torch.log(probs_type + 1e-9), tgt, reduction="batchmean")
            else:
                loss_task_kl = logits.new_tensor(0.0)

            # Weight KL losses by disagreement weight
            if online_type:
                loss = sample_w * (loss_main + 0.3 * loss_task_kl)
            else:
                loss = sample_w * (loss_main + loss_task_kl)

            # Auxiliary online question-type classification loss (trains even when sample_w == 0!)
            if (
                online_type
                and lam_type_ce > 0.0
                and isinstance(type_pred_logits, torch.Tensor)
                and type_id is not None
                and int(type_id) >= 0
            ):
                t_tgt = torch.tensor([int(type_id)], device=logits.device, dtype=torch.long)
                loss_ce = F.cross_entropy(
                    type_pred_logits.unsqueeze(0),
                    t_tgt,
                    label_smoothing=float(getattr(self.args, "type_label_smoothing", 0.05)),
                )
                loss = loss + lam_type_ce * loss_ce

            # Backbone-entropy regularizer (prevents single-backbone collapse, active on informative samples)
            if lam_bb_ent > 0.0 and sample_w > 0.0:
                H_bb = self._entropy_over_backbones(probs_main, agent_names)
                loss = loss - sample_w * lam_bb_ent * H_bb

            # Cost-Aware latency penalty (Pillar 3, using real measured Session 1 latencies)
            if lam_cost > 0.0:
                c_vec = torch.tensor(
                    normalized_agent_cost_vector(
                        agent_names,
                        self.raw_bb_costs,
                        strategy_mults=self.strategy_mults,
                        use_strategy_mult=self.use_strategy_cost,
                    ),
                    device=logits.device,
                    dtype=probs_main.dtype,
                )
                loss = loss + lam_cost * (probs_main * c_vec).sum()

            if loss.requires_grad and (sample_w > 0.0 or (online_type and lam_type_ce > 0.0 and type_id is not None) or lam_cost > 0.0):
                (loss / grad_accum).backward()
                accum_cnt += 1
                if accum_cnt >= grad_accum:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.opt.step()
                    self.opt.zero_grad()
                    accum_cnt = 0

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

        if accum_cnt > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.opt.zero_grad()

        if self.scheduler is not None:
            self.scheduler.step()

        return total_loss / max(n_eval, 1), total_em / max(n_eval, 1), total_f1 / max(n_eval, 1)

    # -------- Evaluation (val/test) --------
    @torch.no_grad()
    def evaluate(
        self,
        graphs: List[HeteroData],
        json_dir: str,
        split_name: str = "val",
        allow_new_llm: bool = True,
        write_logs: bool = True,
    ):
        self.model.eval()
        total_em, total_f1, total_exp_f1, n_eval = 0.0, 0.0, 0.0, 0
        strip_qtype = bool(getattr(self.args, "eval_no_qtype", 0))
        div_alpha = float(getattr(self.args, "diversity_alpha", 0.0))
        cost_beta = float(getattr(self.args, "cost_beta", 0.0))

        if split_name == "val":
            ok_log, bad_log = self.val_correct_log, self.val_incorrect_log
        elif split_name == "test":
            ok_log, bad_log = self.test_correct_log, self.test_incorrect_log
        else:
            ok_log = os.path.join(self.args.out_dir, f"correct_{split_name}.jsonl")
            bad_log = os.path.join(self.args.out_dir, f"incorrect_{split_name}.jsonl")

        if write_logs:
            for p in [ok_log, bad_log]:
                if os.path.exists(p):
                    os.remove(p)

        for idx in tqdm(range(len(graphs)), desc=f"Evaluate[{split_name}]"):
            data = self._sanitize_graph_for_model(graphs[idx], strip_qtype=strip_qtype)
            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out
            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."
            active_mask = self._active_mask(agent_names)
            if not all(active_mask):
                mask_t = torch.tensor(active_mask, dtype=torch.bool, device=logits.device)
                logits = logits.masked_fill(~mask_t, -1e9)
            probs = F.softmax(logits, dim=-1).detach().cpu().tolist()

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

            all_agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=allow_new_llm
            )

            # Smooth expected-F1 reward across active distribution (for stable early stopping!)
            exp_f1 = sum(
                float(probs[i]) * f1_score(all_agent_answers.get(ag, ""), gold)
                for i, ag in enumerate(agent_names)
                if active_mask[i]
            )
            total_exp_f1 += exp_f1

            n_active = sum(1 for m in active_mask if m)
            k_cfg = getattr(self.args, "topk_eval", None)
            k = n_active if (k_cfg is None or int(k_cfg) <= 0 or int(k_cfg) > n_active) else int(k_cfg)
            c_pen = (
                normalized_agent_cost_vector(
                    agent_names,
                    self.raw_bb_costs,
                    strategy_mults=self.strategy_mults,
                    use_strategy_mult=self.use_strategy_cost,
                )
                if cost_beta > 0
                else None
            )
            order_idx = select_agents_diverse_order(
                agent_names,
                probs,
                diversity_alpha=div_alpha,
                cost_penalties=c_pen,
                cost_beta=cost_beta,
                active_mask=active_mask,
            )
            sel_idx = order_idx[:k]
            sel_agents = [agent_names[i] for i in sel_idx]

            probs_topk = {agent_names[i]: float(probs[i]) for i in sel_idx}
            agent_answers_topk = {ag: all_agent_answers.get(ag, "") for ag in sel_agents}
            final_pred = self._aggregate_answers(agent_answers_topk, probs_topk)

            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            if write_logs:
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
                    "per_agent_answers_topk": agent_answers_topk,
                }
                self._write_jsonl(ok_log if em == 1 else bad_log, record)

        denom = max(n_eval, 1)
        self.last_expected_f1 = total_exp_f1 / denom
        return total_em / denom, total_f1 / denom

    @torch.no_grad()
    def evaluate_topk_sweep(
        self,
        graphs: List[HeteroData],
        json_dir: str,
        ks: List[int],
        split_name: str = "test",
        allow_new_llm: bool = False,
        adaptive_ps: Optional[List[float]] = None,
        graph_llm_calls: int = 0,
        save_pred_path: str = "",
        pred_top_p: float = 0.50,
        run_resource_eval: bool = False,
        save_cascade_pred_path: str = "",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Single-pass evaluation across:
          1) Fixed K=1..24 sweep (with configured agg_mode, diversity_alpha, active pool mask)
          2) Per-agent EM/F1 matrix
          3) Adaptive Top-p Pareto sweep (if `adaptive_ps` supplied) with 4-dim resource metrics
          4) Entropy-Gated & Early-Exit Agreement Cascade sweeps (if `run_resource_eval=True`)
        """
        self.model.eval()
        cached_rows: List[Dict[str, Any]] = []
        sums_em = Counter()
        sums_f1 = Counter()
        agent_order: List[str] = []

        strip_qtype = bool(getattr(self.args, "eval_no_qtype", 0))
        div_alpha = float(getattr(self.args, "diversity_alpha", 0.0))
        cost_beta = float(getattr(self.args, "cost_beta", 0.0))
        k_min = int(getattr(self.args, "adaptive_k_min", 1))
        k_max = int(getattr(self.args, "adaptive_k_max", 12))
        graph_build_sec = self._resolve_graph_build_sec(graph_llm_calls)

        all_ans_texts = []
        for idx in tqdm(range(len(graphs)), desc=f"ForwardOnce[{split_name}]"):
            data = self._sanitize_graph_for_model(graphs[idx], strip_qtype=strip_qtype)
            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out
            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."
            active_mask = self._active_mask(agent_names)
            if not all(active_mask):
                mask_t = torch.tensor(active_mask, dtype=torch.bool, device=logits.device)
                logits = logits.masked_fill(~mask_t, -1e9)
            probs = F.softmax(logits, dim=-1).detach().cpu().tolist()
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
                all_ans_texts.append(ans)
                sums_em[ag] += exact_match(ans, gold)
                sums_f1[ag] += f1_score(ans, gold)

            c_vec_full = normalized_agent_cost_vector(
                agent_names,
                self.raw_bb_costs,
                strategy_mults=self.strategy_mults,
                use_strategy_mult=self.use_strategy_cost,
            )
            c_pen = c_vec_full if cost_beta > 0 else None
            order_idx = select_agents_diverse_order(
                agent_names,
                probs,
                diversity_alpha=div_alpha,
                cost_penalties=c_pen,
                cost_beta=cost_beta,
                active_mask=active_mask,
            )
            cached_rows.append({
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "agent_names": agent_names,
                "active_mask": active_mask,
                "probs": probs,
                "order_idx": order_idx,
                "c_pen": c_pen,
                "c_vec_full": c_vec_full,
                "answers": all_answers,
            })

        # Pre-batch semantic vectors once if using Hybrid MBR
        self._ensure_mbr_vecs(all_ans_texts)

        n_eval = len(cached_rows)
        denom = max(n_eval, 1)
        sweep_records: List[Dict[str, Any]] = []
        for k_req in ks:
            total_em, total_f1, total_lat, total_lat_sec, total_tok, total_k = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            pool_sz = 0
            vram_gb = 0.0
            freq = Counter()
            for row in cached_rows:
                agent_names = row["agent_names"]
                active_mask = row["active_mask"]
                active_agents = [ag for i, ag in enumerate(agent_names) if active_mask[i]]
                n_act = len(active_agents)
                if pool_sz == 0:
                    pool_sz = n_act
                    vram_gb = pool_vram_gb(active_agents)
                k = n_act if (k_req <= 0 or k_req > n_act) else int(k_req)
                sel_idx = row["order_idx"][:k]
                sel_agents = [agent_names[i] for i in sel_idx]
                for ag in sel_agents:
                    freq[ag] += 1
                probs_topk = {agent_names[i]: float(row["probs"][i]) for i in sel_idx}
                ans_topk = {ag: row["answers"].get(ag, "") for ag in sel_agents}
                pred = self._aggregate_answers(ans_topk, probs_topk)
                total_em += exact_match(pred, row["gold"])
                total_f1 += f1_score(pred, row["gold"])
                total_k += len(sel_agents)
                total_lat += query_latency_fraction(
                    sel_agents, agent_names, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                )
                total_lat_sec += query_latency_sec(
                    sel_agents, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                    graph_build_sec=graph_build_sec,
                )
                total_tok += estimate_query_tokens(
                    sel_agents, row["answers"], graph_llm_calls=graph_llm_calls,
                    strategy_mults=self.strategy_mults,
                )

            ordered_agents = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
            sweep_records.append({
                "split": split_name,
                "topk": int(k_req),
                "EM": total_em / denom,
                "F1": total_f1 / denom,
                "avg_k": round(total_k / denom, 2),
                "avg_latency_frac": round(total_lat / denom, 4),
                "avg_latency_sec": round(total_lat_sec / denom, 4),
                "avg_est_tokens": round(total_tok / denom, 1),
                "active_pool_size": int(pool_sz),
                "pool_vram_gb": float(vram_gb),
                "avg_total_llm_calls": round(float(graph_llm_calls) + (total_k / denom), 2),
                "agents": [a for a, _ in ordered_agents[: int(k_req)]],
            })

        per_agent_metrics: List[Dict[str, Any]] = []
        for ag in (agent_order or list(sums_em.keys())):
            per_agent_metrics.append({
                "agent_id": ag,
                "EM": round((sums_em[ag] / denom) * 100.0 + 1e-12, 2),
                "F1": round((sums_f1[ag] / denom) * 100.0 + 1e-12, 2),
            })

        pareto_records: List[Dict[str, Any]] = []
        if adaptive_ps:
            for tp in adaptive_ps:
                total_em, total_f1, total_k, total_bb, total_lat = 0.0, 0.0, 0.0, 0.0, 0.0
                total_lat_sec, total_tok = 0.0, 0.0
                pool_sz = 0
                vram_gb = 0.0
                saved_preds = []
                for row in cached_rows:
                    agent_names = row["agent_names"]
                    active_mask = row["active_mask"]
                    if pool_sz == 0:
                        active_agents = [ag for i, ag in enumerate(agent_names) if active_mask[i]]
                        pool_sz = len(active_agents)
                        vram_gb = pool_vram_gb(active_agents)
                    sel_idx = select_agents_adaptive_top_p(
                        agent_names,
                        row["probs"],
                        top_p=float(tp),
                        k_min=k_min,
                        k_max=k_max,
                        diversity_alpha=div_alpha,
                        cost_penalties=row["c_pen"],
                        cost_beta=cost_beta,
                        active_mask=active_mask,
                    )
                    sel_agents = [agent_names[i] for i in sel_idx]
                    probs_sel = {agent_names[i]: float(row["probs"][i]) for i in sel_idx}
                    ans_sel = {ag: row["answers"].get(ag, "") for ag in sel_agents}
                    pred = self._aggregate_answers(ans_sel, probs_sel)
                    em_v = exact_match(pred, row["gold"])
                    f1_v = f1_score(pred, row["gold"])
                    total_em += em_v
                    total_f1 += f1_v
                    total_k += len(sel_agents)
                    total_bb += len({parse_backbone_role(ag)[0] for ag in sel_agents})
                    lat_f = query_latency_fraction(
                        sel_agents, agent_names, self.raw_bb_costs,
                        strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                    )
                    lat_s = query_latency_sec(
                        sel_agents, self.raw_bb_costs,
                        strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                        graph_build_sec=graph_build_sec,
                    )
                    tok_v = estimate_query_tokens(
                        sel_agents, row["answers"], graph_llm_calls=graph_llm_calls,
                        strategy_mults=self.strategy_mults,
                    )
                    total_lat += lat_f
                    total_lat_sec += lat_s
                    total_tok += tok_v
                    if save_pred_path and abs(float(tp) - float(pred_top_p)) < 1e-6:
                        saved_preds.append({
                            "qid_md5": row["qid_md5"],
                            "question": row["question"],
                            "gold": row["gold"],
                            "final_pred": pred,
                            "EM": em_v,
                            "F1": f1_v,
                            "k_used": len(sel_agents),
                            "latency_frac": round(lat_f, 4),
                            "latency_sec": round(lat_s, 4),
                            "est_tokens": int(tok_v),
                            "selected_agents": sel_agents,
                            "agent_probs_selected": probs_sel,
                            "per_agent_answers": row["answers"],
                        })

                avg_k = total_k / denom
                pareto_records.append({
                    "split": split_name,
                    "top_p": float(tp),
                    "EM": round(total_em / denom, 6),
                    "F1": round(total_f1 / denom, 6),
                    "avg_k": round(avg_k, 2),
                    "avg_unique_bb": round(total_bb / denom, 2),
                    "avg_latency_frac": round(total_lat / denom, 4),
                    "avg_latency_sec": round(total_lat_sec / denom, 4),
                    "avg_est_tokens": round(total_tok / denom, 1),
                    "active_pool_size": int(pool_sz),
                    "pool_vram_gb": float(vram_gb),
                    "graph_llm_calls": int(graph_llm_calls),
                    "avg_total_llm_calls": round(float(graph_llm_calls) + avg_k, 2),
                    "diversity_alpha": div_alpha,
                    "cost_beta": cost_beta,
                    "agg_mode": str(getattr(self.args, "agg_mode", "exact")),
                })
                if saved_preds and save_pred_path:
                    with open(save_pred_path, "w", encoding="utf-8") as pf:
                        for sp_rec in saved_preds:
                            pf.write(json.dumps(sp_rec, ensure_ascii=False) + "\n")

        resource_records: List[Dict[str, Any]] = []
        if run_resource_eval:
            resource_records = self.evaluate_resource_strategies(
                cached_rows,
                split_name=split_name,
                graph_llm_calls=graph_llm_calls,
                save_cascade_pred_path=save_cascade_pred_path,
            )

        return sweep_records, per_agent_metrics, pareto_records, resource_records

    def evaluate_resource_strategies(
        self,
        cached_rows: List[Dict[str, Any]],
        split_name: str = "test",
        graph_llm_calls: int = 0,
        save_cascade_pred_path: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Evaluate Entropy-Gated Adaptive K and Early-Exit Agreement Cascade strategies
        using the single-pass `cached_rows` (0 extra model forwards, 0 extra LLM calls).
        """
        if not cached_rows:
            return []
        denom = max(len(cached_rows), 1)
        div_alpha = float(getattr(self.args, "diversity_alpha", 0.0))
        cost_beta = float(getattr(self.args, "cost_beta", 0.0))
        agg_mode = str(getattr(self.args, "agg_mode", "exact"))
        graph_build_sec = self._resolve_graph_build_sec(graph_llm_calls)

        sample_names = cached_rows[0]["agent_names"]
        sample_mask = cached_rows[0]["active_mask"]
        active_agents = [ag for i, ag in enumerate(sample_names) if sample_mask[i]]
        pool_sz = len(active_agents)
        vram_gb = pool_vram_gb(active_agents)

        out: List[Dict[str, Any]] = []

        # 1) Entropy-Gated Adaptive K grid
        entropy_grid = [
            (1, 4, 1.0),
            (1, 6, 1.0),
            (1, 8, 1.0),
            (1, 10, 1.0),
            (2, 8, 0.8),
            (2, 12, 1.0),
        ]
        for k_lo, k_hi, gamma in entropy_grid:
            tot_em, tot_f1, tot_k, tot_bb, tot_lat, tot_lat_s, tot_tok, tot_h = (
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            )
            for row in cached_rows:
                agent_names = row["agent_names"]
                sel_idx, h_norm = select_agents_entropy_gated(
                    agent_names,
                    row["probs"],
                    k_min=k_lo,
                    k_max=k_hi,
                    entropy_gamma=gamma,
                    diversity_alpha=div_alpha,
                    cost_penalties=row["c_pen"],
                    cost_beta=cost_beta,
                    active_mask=row["active_mask"],
                )
                sel_agents = [agent_names[i] for i in sel_idx]
                probs_sel = {agent_names[i]: float(row["probs"][i]) for i in sel_idx}
                ans_sel = {ag: row["answers"].get(ag, "") for ag in sel_agents}
                pred = self._aggregate_answers(ans_sel, probs_sel)
                tot_em += exact_match(pred, row["gold"])
                tot_f1 += f1_score(pred, row["gold"])
                tot_k += len(sel_agents)
                tot_bb += len({parse_backbone_role(ag)[0] for ag in sel_agents})
                tot_h += h_norm
                tot_lat += query_latency_fraction(
                    sel_agents, agent_names, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                )
                tot_lat_s += query_latency_sec(
                    sel_agents, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                    graph_build_sec=graph_build_sec,
                )
                tot_tok += estimate_query_tokens(
                    sel_agents, row["answers"], graph_llm_calls=graph_llm_calls,
                    strategy_mults=self.strategy_mults,
                )
            avg_k = tot_k / denom
            out.append({
                "split": split_name,
                "strategy": "entropy_gated",
                "k_min": int(k_lo),
                "k_max": int(k_hi),
                "entropy_gamma": float(gamma),
                "cost_beta": float(cost_beta),
                "diversity_alpha": float(div_alpha),
                "agg_mode": agg_mode,
                "EM": round(tot_em / denom, 6),
                "F1": round(tot_f1 / denom, 6),
                "avg_k": round(avg_k, 2),
                "avg_unique_bb": round(tot_bb / denom, 2),
                "avg_entropy_norm": round(tot_h / denom, 4),
                "avg_latency_frac": round(tot_lat / denom, 4),
                "avg_latency_sec": round(tot_lat_s / denom, 4),
                "avg_est_tokens": round(tot_tok / denom, 1),
                "active_pool_size": int(pool_sz),
                "pool_vram_gb": float(vram_gb),
                "graph_llm_calls": int(graph_llm_calls),
                "avg_total_llm_calls": round(float(graph_llm_calls) + avg_k, 2),
            })

        # 2) Early-Exit Agreement Cascade grid (18 deduplicated operating points)
        cascade_grid = [
            (2, 6, 0.75, 0.0),
            (2, 6, 0.85, 0.0),
            (2, 6, 0.95, 0.0),
            (2, 8, 0.75, 0.0),
            (2, 8, 0.85, 0.0),
            (2, 8, 0.95, 0.0),
            (2, 8, 1.00, 0.0),
            (2, 10, 0.85, 0.0),
            (2, 10, 0.95, 0.0),
            (3, 10, 0.85, 0.0),
            (2, 6, 0.85, 0.8),
            (2, 8, 0.75, 0.8),
            (2, 8, 0.85, 0.8),
            (2, 8, 0.95, 0.8),
            (2, 10, 0.85, 0.8),
            (2, 6, 0.85, 1.5),
            (2, 8, 0.85, 1.5),
            (3, 10, 0.85, 1.5),
        ]
        target_pred_cfg = (2, 8, 0.85, 0.8)
        for k_init, k_hi, a_thr, c_beta in cascade_grid:
            tot_em, tot_f1, tot_k, tot_bb, tot_lat, tot_lat_s, tot_tok, tot_exit = (
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            )
            saved_preds: List[Dict[str, Any]] = []
            want_save = bool(save_cascade_pred_path) and ((k_init, k_hi, a_thr, c_beta) == target_pred_cfg)
            for row in cached_rows:
                agent_names = row["agent_names"]
                c_pen = row["c_vec_full"] if c_beta > 0 else None
                sel_idx, meta = select_agents_cascade_early_exit(
                    agent_names,
                    row["probs"],
                    row["answers"],
                    k_init=k_init,
                    k_max=k_hi,
                    agree_thresh=a_thr,
                    min_valid=2,
                    diversity_alpha=div_alpha,
                    cost_penalties=c_pen,
                    cost_beta=c_beta,
                    active_mask=row["active_mask"],
                )
                sel_agents = [agent_names[i] for i in sel_idx]
                probs_sel = {agent_names[i]: float(row["probs"][i]) for i in sel_idx}
                ans_sel = {ag: row["answers"].get(ag, "") for ag in sel_agents}
                pred = self._aggregate_answers(ans_sel, probs_sel)
                em_v = exact_match(pred, row["gold"])
                f1_v = f1_score(pred, row["gold"])
                lat_f = query_latency_fraction(
                    sel_agents, agent_names, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                )
                lat_s = query_latency_sec(
                    sel_agents, self.raw_bb_costs,
                    strategy_mults=self.strategy_mults, use_strategy_mult=self.use_strategy_cost,
                    graph_build_sec=graph_build_sec,
                )
                tok_v = estimate_query_tokens(
                    sel_agents, row["answers"], graph_llm_calls=graph_llm_calls,
                    strategy_mults=self.strategy_mults,
                )
                tot_em += em_v
                tot_f1 += f1_v
                tot_k += len(sel_agents)
                tot_bb += len({parse_backbone_role(ag)[0] for ag in sel_agents})
                tot_lat += lat_f
                tot_lat_s += lat_s
                tot_tok += tok_v
                if meta["exited_early"]:
                    tot_exit += 1.0
                if want_save:
                    saved_preds.append({
                        "qid_md5": row["qid_md5"],
                        "question": row["question"],
                        "gold": row["gold"],
                        "final_pred": pred,
                        "EM": em_v,
                        "F1": f1_v,
                        "k_used": int(meta["k_used"]),
                        "exited_early": bool(meta["exited_early"]),
                        "agree_ratio": float(meta["agree_ratio"]),
                        "latency_frac": round(lat_f, 4),
                        "latency_sec": round(lat_s, 4),
                        "est_tokens": int(tok_v),
                        "selected_agents": sel_agents,
                        "selected_answers": {ag: row["answers"].get(ag, "") for ag in sel_agents},
                        "full_pool_answers": row["answers"],
                    })

            if want_save and saved_preds:
                with open(save_cascade_pred_path, "w", encoding="utf-8") as cf:
                    for cp in saved_preds:
                        cf.write(json.dumps(cp, ensure_ascii=False) + "\n")

            avg_k = tot_k / denom
            out.append({
                "split": split_name,
                "strategy": "early_exit_cascade",
                "k_init": int(k_init),
                "k_max": int(k_hi),
                "agree_thresh": float(a_thr),
                "cost_beta": float(c_beta),
                "diversity_alpha": float(div_alpha),
                "agg_mode": agg_mode,
                "EM": round(tot_em / denom, 6),
                "F1": round(tot_f1 / denom, 6),
                "avg_k": round(avg_k, 2),
                "early_exit_rate": round(tot_exit / denom, 4),
                "avg_unique_bb": round(tot_bb / denom, 2),
                "avg_latency_frac": round(tot_lat / denom, 4),
                "avg_latency_sec": round(tot_lat_s / denom, 4),
                "avg_est_tokens": round(tot_tok / denom, 1),
                "active_pool_size": int(pool_sz),
                "pool_vram_gb": float(vram_gb),
                "graph_llm_calls": int(graph_llm_calls),
                "avg_total_llm_calls": round(float(graph_llm_calls) + avg_k, 2),
            })

        return out
