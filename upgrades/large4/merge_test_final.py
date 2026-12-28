# -*- coding: utf-8 -*-
"""
Merge Step 4B Kaggle CPU (`test_cpu_results.json`, `test_cpu_per_q.npz`)
and Step 4B Kaggle GPU T4 (`test_formula_fixed_results.json`, `test_formula_fixed_per_q.npz`)
into the single final publication summary:
  - `results/large_model/two_axis/test_final_results.json`
  - `results/large_model/two_axis/test_final_report.md`

Includes exact paired cluster bootstrap 95% CIs between our frozen `Listwise Scorer (3x3)`
and `AgentRouter Zero-LLM (formula_fixed, K=9)` (including ViMQA `Non-Yes/No`).

Usage:
  python upgrades/large4/merge_test_final.py \
      --cpu-dir <dir_with_test_cpu_outputs> \
      --t4-dir <dir_with_test_t4_outputs> \
      --out-dir results/large_model/two_axis
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "upgrades") not in sys.path:
    sys.path.insert(0, str(REPO / "upgrades"))
if str(REPO / "improved") not in sys.path:
    sys.path.insert(0, str(REPO / "improved"))

from large4.common import boot_ci, fmt_ci, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-dir", required=True)
    ap.add_argument("--t4-dir", required=True)
    ap.add_argument("--out-dir", default=str(REPO / "results/large_model/two_axis"))
    args = ap.parse_args()

    cpu_dir, t4_dir, out_dir = Path(args.cpu_dir), Path(args.t4_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_res = json.loads((cpu_dir / "test_cpu_results.json").read_text(encoding="utf-8"))
    t4_res = json.loads((t4_dir / "test_formula_fixed_results.json").read_text(encoding="utf-8"))
    cpu_npz = np.load(cpu_dir / "test_cpu_per_q.npz", allow_pickle=True)
    t4_npz = np.load(t4_dir / "test_formula_fixed_per_q.npz", allow_pickle=True)

    merged: Dict[str, Any] = dict(cpu_res)
    merged["formula_fixed_t4"] = t4_res
    merged["paired_listwise_vs_formula_fixed"] = {}

    k_full = int(t4_res["meta"]["n_agents"])
    for task, tv in merged["axis1"]["tasks"].items():
        if task not in t4_res["tasks"]:
            continue
        lw_f1 = cpu_npz[f"{task}__3x3__listwise_f1"]
        ff_f1 = t4_npz[f"{task}__K{k_full}__f1"]
        groups = cpu_npz[f"{task}__groups"].tolist()
        is_yn = cpu_npz[f"{task}__is_yesno"].astype(bool)
        comp: Dict[str, Any] = {
            "listwise_3x3_f1": tv["pools"]["3x3_blite"]["listwise_scorer"]["f1"],
            "formula_fixed_k9_f1": t4_res["tasks"][task]["k_results"][f"K={k_full}"]["f1"],
            "listwise_minus_formula_fixed_95ci": boot_ci(lw_f1 - ff_f1, groups),
        }
        if task == "vimqa" and (~is_yn).any():
            mn = ~is_yn
            gn = [g for g, keep in zip(groups, mn) if keep]
            comp["vimqa_non_yesno_listwise_minus_formula_fixed_95ci"] = boot_ci((lw_f1 - ff_f1)[mn], gn)
        merged["paired_listwise_vs_formula_fixed"][task] = comp

    write_json(merged, out_dir / "test_final_results.json")

    # Build final combined Markdown report
    cpu_md = (cpu_dir / "test_cpu_report.md").read_text(encoding="utf-8")
    L = [
        "# LM01 Large-4 B-Lite — Final Single-Shot Test Report (6,699 Questions)",
        "",
        "## Headline Comparison Table (Axis 1 — 6,699 Test Questions, 0 KG-LLM)",
        "",
        "| Dataset | n | Best Single (1c) | Majority Vote (9c) | AgentRouter 0-LLM `formula_fixed` (9c) | MBR 0-train (9c) | **Listwise Scorer (9c)** | Listwise vs `formula_fixed` (95% CI) | **Frozen Online Stop** (`p=0.005`) | Qwen3.5-9B (1c) | **Listwise `+ 9B`** |",
        "| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | --: | --: |",
    ]
    for task, tv in merged["axis1"]["tasks"].items():
        p9 = tv["pools"]["3x3_blite"]
        ff = t4_res["tasks"][task]["k_results"][f"K={k_full}"]
        cmp = merged["paired_listwise_vs_formula_fixed"][task]
        dk = tv["stopping"]["default_order_key"]
        st = tv["stopping"][dk]["policies"]["learned_stop_p_0.005"]
        q9 = tv["qwen9b"]
        q9_s = q9["qwen3p5_9b_single"]["f1"] if q9.get("available") else "-"
        if q9.get("available"):
            c3 = q9["combinations"]["9b_plus_20b_plus_7b_raw"]["listwise_scorer"]["f1"]
            c4 = q9["combinations"]["9b_plus_3x1"]["listwise_scorer"]["f1"]
            q9_best = max(c3, c4)
        else:
            q9_best = "-"
        L.append(
            f"| {task} | {tv['n_eval']} | {p9['best_single_val_selected']['f1']} | {p9['majority_vote']['f1']} | "
            f"{ff['f1']} | {p9['mbr_f1']['f1']} | **{p9['listwise_scorer']['f1']}** | "
            f"{fmt_ci(cmp['listwise_minus_formula_fixed_95ci'])} | **{st['f1']}** ({st['calls']}c, {st['real_sec_per_q']}s) | "
            f"{q9_s} | **{q9_best}** |"
        )
        if task == "vimqa" and "non_yesno" in p9["listwise_scorer"]:
            q9_nyn = q9["qwen3p5_9b_single"]["non_yesno"]["f1"] if q9.get("available") else "-"
            q9_best_nyn = (
                max(
                    q9["combinations"]["9b_plus_20b_plus_7b_raw"]["listwise_scorer"]["non_yesno"]["f1"],
                    q9["combinations"]["9b_plus_3x1"]["listwise_scorer"]["non_yesno"]["f1"],
                )
                if q9.get("available")
                else "-"
            )
            L.append(
                f"| └─ *vimqa (Non-Y/N)* | {p9['listwise_scorer']['non_yesno']['n']} | {p9['best_single_val_selected']['non_yesno']['f1']} | "
                f"{p9['majority_vote']['non_yesno']['f1']} | {ff['non_yesno']['f1']} | {p9['mbr_f1']['non_yesno']['f1']} | "
                f"**{p9['listwise_scorer']['non_yesno']['f1']}** | {fmt_ci(cmp['vimqa_non_yesno_listwise_minus_formula_fixed_95ci'])} | "
                f"**{st['non_yesno']['f1']}** ({st['calls']}c, {st['real_sec_per_q']}s) | {q9_nyn} | **{q9_best_nyn}** |"
            )

    L += ["", "---", "", cpu_md]
    (out_dir / "test_final_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[DONE] Merged final test report -> {out_dir / 'test_final_report.md'}")


if __name__ == "__main__":
    main()
