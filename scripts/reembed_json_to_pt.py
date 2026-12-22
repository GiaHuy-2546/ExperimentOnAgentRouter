#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
Re-embed JSON graphs and save ordered .pt (supports Baseline id_only and Phase 2 rich multilingual embeddings,
entity structural features, and bidirectional relation edges).
"""

import re
import json
import time
from typing import List, Optional, Tuple, Dict, Any

from tqdm import tqdm
import torch

from graph_build import embed_nodes, to_hetero
from graph_build.embedders import HFBertEmbedder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json_dir", type=str, required=True, help="Folder containing *.graph.json")
    p.add_argument("--out_pt", type=str, required=True, help="Output .pt path")
    p.add_argument("--embed", type=int, default=1, help="1 = HF embedder; 0 = hashed embeddings")
    p.add_argument("--model_name", type=str, default="bert-base-uncased")
    p.add_argument("--pooling", type=str, choices=["mean", "cls", "first_last_avg"], default="mean")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", type=str, default="auto", help="'auto'|'cpu'|'cuda'|'mps'")
    p.add_argument("--hash_dim", type=int, default=256, help="dim for hash_vec when --embed=0")
    p.add_argument("--embed_mode", type=str, choices=["id_only", "rich"], default="id_only",
                   help="'id_only' = Baseline; 'rich' = H1 real question + agent profile + typed entity text")
    p.add_argument("--include_struct_feat", type=int, default=0,
                   help="1 = attach [E, 12] structural metadata tensor to entity nodes (H1)")
    p.add_argument("--bidirectional_rel", type=int, default=0,
                   help="1 = ensure inc:src_rev and inc:tgt_rev reverse edges exist in HeteroData (H1)")
    p.add_argument("--file_suffix", type=str, default=".graph.json", help="File suffix to load")
    p.add_argument("--verify_n", type=int, default=5, help="Print N samples for sanity check")
    return p.parse_args()


def try_parse_leading_int(s: str) -> Optional[int]:
    m = re.match(r"^\s*0*([0-9]{1,})", s)
    return int(m.group(1)) if m else None


def collect_json_files(json_dir: str, suffix: str) -> List[str]:
    files = [os.path.join(json_dir, f) for f in os.listdir(json_dir) if f.endswith(suffix)]
    return sorted(files)


def extract_example_id(g: Dict[str, Any], fname: str, fallback_idx: int) -> int:
    exid = None
    meta = g.get("meta", {})
    if isinstance(meta, dict):
        exid = meta.get("example_id", None)
        if isinstance(exid, str):
            try:
                exid = int(exid)
            except Exception:
                exid = None
    if isinstance(exid, int):
        return exid
    base = os.path.basename(fname)
    n = try_parse_leading_int(base)
    if isinstance(n, int):
        return n
    return fallback_idx + 1


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)

    embedder = None
    if int(args.embed) == 1:
        embedder = HFBertEmbedder(
            model_name=args.model_name,
            pooling=args.pooling,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=(None if args.device == "auto" else args.device),
        )

    files = collect_json_files(args.json_dir, args.file_suffix)
    if not files:
        raise FileNotFoundError(f"No *{args.file_suffix} found under {args.json_dir}")

    hetero_list: List[Tuple[int, Any]] = []
    t_pure0 = time.time()
    pbar = tqdm(total=len(files), desc="Re-embed JSON graphs", unit="file")
    for idx, fp in enumerate(files):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                g = json.load(f)

            exid = extract_example_id(g, fp, idx)
            emb_map = embed_nodes(
                embedder if int(args.embed) == 1 else None,
                g,
                dim_hash=args.hash_dim,
                embed_mode=args.embed_mode,
            )
            hetero = to_hetero(
                g,
                emb_map,
                include_struct_feat=bool(args.include_struct_feat),
                add_bidirectional_rel=bool(args.bidirectional_rel),
            )

            hetero.question_text = g.get("question", "")
            hetero.answer_text = g.get("answer", "")
            qtype = g.get("question type", None)
            if isinstance(qtype, str) and qtype.strip():
                hetero.question_type = qtype
            agents = g.get("agents", [])
            if isinstance(agents, list):
                hetero.agent_names = [str(a.get("id")) for a in agents if isinstance(a, dict) and a.get("id")]
            hetero.example_id = int(exid)
            hetero.meta = g.get("meta", {})

            hetero_list.append((exid, hetero))
        except Exception as e:
            print(f"[WARN] Failed on {fp}: {e}")
        pbar.update(1)
    pbar.close()

    hetero_list.sort(key=lambda x: x[0])
    data_in_order = [h for _, h in hetero_list]
    torch.save(data_in_order, args.out_pt)
    pure_sec = time.time() - t_pure0
    tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
    if tlog:
        with open(tlog, "a", encoding="utf-8") as tf:
            tf.write(
                json.dumps(
                    {
                        "stage": f"phase1c_embed_{args.embed_mode}",
                        "pure_sec": round(pure_sec, 3),
                        "n_items": len(data_in_order),
                    }
                )
                + "\n"
            )

    print(
        f"[OK] Saved {len(data_in_order)} graphs -> {args.out_pt} "
        f"(model={args.model_name}, mode={args.embed_mode}, struct={args.include_struct_feat}, "
        f"bidir={args.bidirectional_rel}, pure={pure_sec:.2f}s)"
    )

    ver_n = max(0, int(args.verify_n))
    for i in range(min(ver_n, len(data_in_order))):
        d = data_in_order[i]
        q = getattr(d, "question_text", None)
        qt = getattr(d, "question_type", None)
        an = getattr(d, "agent_names", None)
        sf = getattr(d["entity"], "struct_feat", None)
        print(
            "[VERIFY]",
            {
                "i": i,
                "example_id": getattr(d, "example_id", None),
                "question": (q[:100] + "..." if isinstance(q, str) and len(q) > 100 else q),
                "question_type": qt,
                "num_agents": len(an) if isinstance(an, list) else 0,
                "edge_types": [et[1] for et in d.edge_types],
                "struct_feat_shape": list(sf.shape) if sf is not None else None,
            },
        )


if __name__ == "__main__":
    main()
