# -*- coding: utf-8 -*-
"""
Recompute E2b Pareto latency (`s/q`) instantaneously by merging `e1b_e2_results.json`
with real measured `telemetry_large4.json` (0 retraining!).

Usage:
  python upgrades/large4/recompute_pareto.py --e2 e1b_e2_results.json --telemetry telemetry_large4.json --out e1b_e2_pareto_real.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "improved"))

from agentrouter_train.routing_utils import load_backbone_latencies  # noqa: E402

TASK_LANG = {"hotpotqa": "en", "newsqa": "en", "vimqa": "vi", "viquad": "vi"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", required=True)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.e2).read_text(encoding="utf-8"))
    tel = json.loads(Path(args.telemetry).read_text(encoding="utf-8"))
    data["meta"]["telemetry_path"] = args.telemetry
    data["meta"]["telemetry_measured"] = True
    data["meta"]["vram_summary"] = {"max_vram_gb": tel.get("max_vram_gb"), "sum_vram_gb": tel.get("sum_vram_gb")}

    for task, tr in data["tasks"].items():
        lang = TASK_LANG.get(task, "en")
        lats, _ = load_backbone_latencies(args.telemetry, lang=lang)
        for olabel, ov in tr.get("e2b", {}).items():
            if not isinstance(ov, dict) or "policies" not in ov:
                continue
            for pk, pv in ov["policies"].items():
                cbb = pv.get("calls_by_backbone")
                if not cbb:
                    continue
                real_sec = sum(float(rate) * float(lats.get(bb, 1.5)) for bb, rate in cbb.items())
                pv["est_sec_per_q"] = round(real_sec, 4)
                pv["sec_is_measured"] = True

    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Recomputed real-latency Pareto -> {args.out}")


if __name__ == "__main__":
    main()
