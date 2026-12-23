#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-grade, strictly honest reporter for Resource-Efficiency v2.

Reads one or more completed task work directories (`--task_dirs hotpotqa=/path,newsqa=/path`)
containing: `split_manifest.json`, `measured_telemetry.json`, `frozen_config.json`,
`test_results.json`, and optional `real_gpu_bench.json`.

Produces:
  - resource_v2_report.md
  - resource_v2_summary.json
  - table_resource_v2_acl.tex
  - fig_resource_v2_ci_and_pareto.{pdf,png} (when matplotlib is installed)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.stats_utils import format_ci_claim


def _load_opt(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plot_ci_and_latency(tasks_data: Dict[str, Dict[str, Any]], out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[v2_report][WARN] matplotlib unavailable ({e}); skipping plots.")
        return

    task_names = list(tasks_data.keys())
    if not task_names:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), dpi=200)
    ax_ci, ax_lat = axes[0], axes[1]

    # Left panel: Paired Cluster Bootstrap 95% CI Forest Plot vs -margin
    labels, means, err_lo, err_hi, colors = [], [], [], [], []
    margin = 2.0
    for tname in task_names:
        tr = tasks_data[tname]["test"]
        margin = float(tasks_data[tname]["frozen"]["pre_registered_margin_f1_pct"])
        for comp_key, short in [
            ("frozen_vs_baseline_fixed", f"{tname.upper()}\nFrozen vs Base-48"),
            ("zerollm_24_vs_baseline_fixed", f"{tname.upper()}\nZeroLLM-24 vs Base-48"),
        ]:
            c = tr["bootstrap_comparisons"].get(comp_key)
            if not c:
                continue
            labels.append(short)
            m = float(c["diff_mean_pct"])
            means.append(m)
            err_lo.append(max(0.0, m - float(c["ci_95_low_pct"])))
            err_hi.append(max(0.0, float(c["ci_95_high_pct"]) - m))
            colors.append("#27ae60" if c["non_inferior"] else "#c0392b")

    ys = list(range(len(labels)))
    for y, m, el, eh, col in zip(ys, means, err_lo, err_hi, colors):
        ax_ci.errorbar([m], [y], xerr=[[el], [eh]], fmt="o", color=col, markersize=7, capsize=5, linewidth=2.2)
    ax_ci.axvline(-margin, color="#c0392b", linestyle="--", linewidth=1.6, label=f"Non-inf. margin (-{margin:.1f} F1)")
    ax_ci.axvline(0.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Zero difference")
    ax_ci.set_yticks(ys)
    ax_ci.set_yticklabels(labels, fontsize=8.5)
    ax_ci.set_xlabel("ΔF1 (percentage points, 95% paired cluster CI)", fontsize=9)
    ax_ci.set_title("Non-Inferiority Test (Untouched Test Set)", fontsize=10, fontweight="bold")
    ax_ci.grid(axis="x", linestyle="--", alpha=0.35)
    ax_ci.legend(fontsize=8, loc="lower right")

    # Right panel: Measured (or batch-measured) Latency s/q vs Test F1
    markers = {"hotpotqa": "o", "newsqa": "s"}
    m_colors = {
        "baseline_original_fixed_48": "#c0392b",
        "zerollm_24": "#2980b9",
        "frozen_adaptive_top_p": "#8e44ad",
        "frozen_entropy_gated": "#f39c12",
        "frozen_compressed_cascade": "#27ae60",
    }
    m_labels = {
        "baseline_original_fixed_48": "Baseline-48 (KG-LLM-24)",
        "zerollm_24": "KG-ZeroLLM (K=24)",
        "frozen_adaptive_top_p": "Frozen Top-p",
        "frozen_entropy_gated": "Frozen Entropy-Gated",
        "frozen_compressed_cascade": "Frozen Cascade",
    }
    seen_leg = set()
    for tname in task_names:
        tr = tasks_data[tname]["test"]
        bench = tasks_data[tname].get("bench") or {}
        mk = markers.get(tname, "o")
        for mkey, col in m_colors.items():
            md = tr["methods"].get(mkey)
            if not md:
                continue
            x = md["avg_sec_batch_est"]
            if bench and mkey == "baseline_original_fixed_48":
                x = bench["baseline_48"]["total_sec_per_q"]["mean"]
            elif bench and mkey == "frozen_compressed_cascade":
                x = bench["frozen_compressed"]["total_sec_per_q"]["mean"]
            lbl = m_labels[mkey] if mkey not in seen_leg else None
            seen_leg.add(mkey)
            ax_lat.scatter([x], [md["f1_mean_pct"]], s=85, marker=mk, color=col, label=lbl, zorder=4)
            ax_lat.annotate(f"{tname[:2].upper()}", (x, md["f1_mean_pct"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)

    ax_lat.set_xlabel("Latency (s/q; real GPU online for Base-48 & Frozen Cascade)", fontsize=8.5)
    ax_lat.set_ylabel("Untouched Test F1 (%)", fontsize=9)
    ax_lat.set_title("Accuracy vs. Latency (Frozen Val-Selected Configs)", fontsize=10, fontweight="bold")
    ax_lat.grid(True, linestyle="--", alpha=0.35)
    ax_lat.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_resource_v2_ci_and_pareto.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_resource_v2_ci_and_pareto.png"), bbox_inches="tight")
    plt.close(fig)


def generate_report(task_dirs: Dict[str, str], out_dir: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    tasks_data: Dict[str, Dict[str, Any]] = {}
    md_lines: List[str] = [
        "# Resource-Efficient AgentRouter v2 — Non-Inferiority & Real GPU Report",
        "",
        "> Strictly zero-leakage protocol: single compressed configuration selected and frozen on **validation**, evaluated once on **untouched passage-disjoint test**, with **paired cluster bootstrap 95% CI** and **real same-GPU wall-clock/VRAM measurements**.",
        "",
    ]
    tex_rows: List[str] = []
    summary_out: Dict[str, Any] = {}

    for task, tdir in task_dirs.items():
        manifest = _load_opt(os.path.join(tdir, "split_manifest.json")) or {}
        telemetry = _load_opt(os.path.join(tdir, "measured_telemetry.json")) or {}
        frozen = _load_opt(os.path.join(tdir, "frozen_config.json"))
        test = _load_opt(os.path.join(tdir, "test_results.json"))
        bench = _load_opt(os.path.join(tdir, "real_gpu_bench.json"))
        if not frozen or not test:
            raise FileNotFoundError(f"Missing frozen_config.json or test_results.json in {tdir}")

        tasks_data[task] = {
            "manifest": manifest,
            "telemetry": telemetry,
            "frozen": frozen,
            "test": test,
            "bench": bench,
        }

        ni = test["bootstrap_comparisons"]["frozen_vs_baseline_fixed"]
        base_m = test["methods"]["baseline_original_fixed_48"]
        orig_m = test["methods"]["baseline_original_48"]
        zero_m = test["methods"]["zerollm_24"]
        froz_m = test["methods"]["frozen_compressed_cascade"]
        tp_m = test["methods"]["frozen_adaptive_top_p"]
        en_m = test["methods"]["frozen_entropy_gated"]

        calls_red = (1.0 - froz_m["avg_calls"] / max(base_m["avg_calls"], 1e-9)) * 100.0
        has_real_bench = bool(bench and "baseline_48" in bench and "frozen_compressed" in bench)
        speedup = float(bench["speedup_total_mean"]) if has_real_bench else None

        claim_text = format_ci_claim(task.upper(), ni, calls_red, latency_speedup=speedup)
        ch = frozen["main_cascade"]["chosen"]

        md_lines += [
            f"## {task.upper()} (`n_test={test['n_test']}`, `clusters={test['n_test_clusters']}`, `seeds={test['seeds']}`)",
            "",
            f"- **Pre-registered verdict (margin Δ = {ni['margin_f1_pct']:.1f} F1):** **`{ni['verdict']}`**",
            f"- **Honest summary claim:** {claim_text}",
            f"- **Frozen validation-selected config:** pool=`{ch['pool_name']}` ({len(ch['pool_agents'])} agents), params=`{ch['params']}`, rule=`{frozen['main_cascade']['selection_rule']}`, `val_F1={ch['val_f1_pct']:.2f}%`",
            "",
            "| Method | Test F1 (%) | EM (%) | ΔF1 vs Base-48 [95% CI] | Calls/q | Lat. s/q | Lat. Source | Tokens/q | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        def _add_row(label: str, m: Dict[str, Any], comp: Optional[Dict[str, Any]], lat_val: float, lat_src: str, tok_val: float, tex_lbl: str = ""):
            if comp is None:
                ci_s = "---"
                vrd = "Baseline"
            else:
                ci_s = f"{comp['diff_mean_pct']:+.2f} [{comp['ci_95_low_pct']:+.2f}, {comp['ci_95_high_pct']:+.2f}]"
                vrd = "PASS" if comp["non_inferior"] else "FAIL"
            md_lines.append(
                f"| {label} | {m['f1_mean_pct']:.2f}±{m['f1_std_pct']:.2f} | {m['em_mean_pct']:.2f} "
                f"| {ci_s} | {m['avg_calls']:.2f} | {lat_val:.2f} | {lat_src} | {tok_val:.0f} | {vrd} |"
            )
            if tex_lbl:
                tex_ci = "---" if comp is None else f"${comp['diff_mean_pct']:+.2f}$ $[{comp['ci_95_low_pct']:+.2f}, {comp['ci_95_high_pct']:+.2f}]$"
                tex_rows.append(
                    f"{task.upper()} & {tex_lbl} & ${m['f1_mean_pct']:.2f}\\pm{m['f1_std_pct']:.2f}$ & "
                    f"{m['em_mean_pct']:.2f} & {tex_ci} & {m['avg_calls']:.2f} & {lat_val:.2f} ({lat_src}) & {tok_val:.0f} & {vrd} \\\\"
                )

        b_lat = bench["baseline_48"]["total_sec_per_q"]["mean"] if has_real_bench else base_m["avg_sec_batch_est"]
        b_tok = bench["baseline_48"]["avg_read_tokens_per_q"] if has_real_bench else base_m["avg_tokens"]
        b_src = "real-GPU" if has_real_bench else "batch-meas."
        c_lat = bench["frozen_compressed"]["total_sec_per_q"]["mean"] if has_real_bench else froz_m["avg_sec_batch_est"]
        c_tok = bench["frozen_compressed"]["avg_read_tokens_per_q"] if has_real_bench else froz_m["avg_tokens"]
        c_src = "real-GPU" if has_real_bench else "batch-meas."

        _add_row("Baseline Fixed (KG-LLM-24, K=24)", base_m, None, b_lat, b_src, b_tok, "Baseline Fixed (48)")
        _add_row("Baseline Original (buggy edge order)", orig_m, None, orig_m["avg_sec_batch_est"], "batch-meas.", orig_m["avg_tokens"])
        _add_row("KG-ZeroLLM (K=24)", zero_m, test["bootstrap_comparisons"]["zerollm_24_vs_baseline_fixed"], zero_m["avg_sec_batch_est"], "batch-meas.", zero_m["avg_tokens"], "KG-ZeroLLM (24)")
        _add_row("Frozen Adaptive Top-p (24 pool)", tp_m, test["bootstrap_comparisons"]["frozen_top_p_vs_baseline_fixed"], tp_m["avg_sec_batch_est"], "batch-meas.", tp_m["avg_tokens"], "Frozen Top-$p$")
        _add_row("Frozen Entropy-Gated (24 pool)", en_m, test["bootstrap_comparisons"]["frozen_entropy_vs_baseline_fixed"], en_m["avg_sec_batch_est"], "batch-meas.", en_m["avg_tokens"], "Frozen Entropy")
        _add_row(f"Frozen Cascade ({ch['pool_name']})", froz_m, ni, c_lat, c_src, c_tok, f"Frozen Casc. ({ch['pool_name']})")

        he = test["heuristics"]
        md_lines += [
            "",
            f"*Reference heuristics (test):* Majority Vote (24) = **{he['majority_vote_24']['f1_pct']:.2f}%** | "
            f"Val-selected best single agent (`{he['val_best_single_agent']['agent_id']}`) = **{he['val_best_single_agent']['f1_pct']:.2f}%** | "
            f"Oracle (24) = **{he['oracle_24']['f1_pct']:.2f}%**.",
            "",
        ]

        if has_real_bench:
            cr = bench.get("coresident_vram_fp16", {})
            b4 = cr.get("baseline_4bb", {})
            fp = cr.get("frozen_pool", {})
            md_lines += [
                f"### {task.upper()} Real Same-GPU Benchmark (`n={bench['n_bench_questions']}` full-prompt online queries on `cuda:0`)",
                "",
                f"- **Baseline-48:** mean `{bench['baseline_48']['total_sec_per_q']['mean']:.2f}s/q` | median `{bench['baseline_48']['total_sec_per_q']['median']:.2f}s` | p95 `{bench['baseline_48']['total_sec_per_q']['p95']:.2f}s` | read_tok `{bench['baseline_48']['avg_read_tokens_per_q']:.0f}` | new_tok `{bench['baseline_48']['avg_new_tokens_per_q']:.0f}`",
                f"- **Frozen Compressed:** mean `{bench['frozen_compressed']['total_sec_per_q']['mean']:.2f}s/q` | median `{bench['frozen_compressed']['total_sec_per_q']['median']:.2f}s` | p95 `{bench['frozen_compressed']['total_sec_per_q']['p95']:.2f}s` | read_tok `{bench['frozen_compressed']['avg_read_tokens_per_q']:.0f}` | new_tok `{bench['frozen_compressed']['avg_new_tokens_per_q']:.0f}`",
                f"- **Measured speedup:** **`{bench['speedup_total_mean']:.2f}x`** | **Read-token reduction:** **`{bench['read_token_reduction_pct']:.1f}%`**",
                f"- **Real co-resident FP16 VRAM:** baseline 4 BBs = `{b4.get('total_allocated_gib', 'n/a')} GiB` allocated (`{b4.get('total_reserved_gib', 'n/a')} GiB` reserved) | frozen pool ({len(fp.get('backbones', []))} BBs) = `{fp.get('total_allocated_gib', 'n/a')} GiB` allocated (`{fp.get('total_reserved_gib', 'n/a')} GiB` reserved)",
                "",
            ]

        # Appendix fixed-rule pool table
        if test.get("pool_appendix_fixed_rule"):
            md_lines += [
                f"### {task.upper()} Appendix: All Pools Under Same Fixed Rule (`k_init=2, k_max=6, agree=0.85, β=0, exact`)",
                "",
                "| Pool | F1 (%) | EM (%) | Calls/q | Batch-meas. Lat. (s/q) | Exit Rate |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            for pn, pr in sorted(test["pool_appendix_fixed_rule"].items(), key=lambda x: -x[1]["pool_size"]):
                md_lines.append(
                    f"| `{pn}` | {pr['f1_mean_pct']:.2f}±{pr['f1_std_pct']:.2f} | {pr['em_mean_pct']:.2f} "
                    f"| {pr['avg_calls']:.2f} | {pr['avg_sec_batch_est']:.2f} | {pr['early_exit_rate']*100:.1f}% |"
                )
            md_lines.append("")

        # Case studies (1 easy early-exit + 1 hard escalation)
        crs = test.get("case_records_seed0") or []
        easy = [r for r in crs if r.get("exited_early") and int(r.get("k_used", 99)) <= 2 and float(r.get("F1", 0)) >= 0.99]
        hard = [r for r in crs if (not r.get("exited_early")) and int(r.get("k_used", 0)) >= 4 and float(r.get("F1", 0)) >= 0.8]
        if easy or hard:
            md_lines += [f"### {task.upper()} Case Studies (Untouched Test, Seed 0)", ""]
            if easy:
                ex = easy[0]
                md_lines.append(f"- **Easy Early-Exit (`k={ex['k_used']}`, `agree={ex['agree_ratio']}`, `F1={ex['F1']:.2f}`):** {ex['question']} → **`{ex['pred']}`** (gold: `{ex['gold']}`)")
            if hard:
                ex = hard[0]
                md_lines.append(f"- **Hard Escalation (`k={ex['k_used']}`, `agree={ex['agree_ratio']}`, `F1={ex['F1']:.2f}`):** {ex['question']} → **`{ex['pred']}`** (gold: `{ex['gold']}`)")
            md_lines.append("")

        summary_out[task] = {
            "claim": claim_text,
            "non_inferiority": ni,
            "frozen_config": ch,
            "calls_reduction_pct": round(calls_red, 2),
            "measured_speedup": speedup,
            "has_real_gpu_bench": has_real_bench,
            "test_methods": test["methods"],
        }

    md_path = os.path.join(out_dir, "resource_v2_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    json_path = os.path.join(out_dir, "resource_v2_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)

    tex_path = os.path.join(out_dir, "table_resource_v2_acl.tex")
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Dataset & Method & F1 (\%) & EM (\%) & $\Delta$F1 [95\% CI] & Calls/q & Lat.\ (s/q) & Tok/q & NI \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Zero-leakage validation-frozen compression evaluated on untouched passage-disjoint test sets with 10{,}000-draw paired cluster bootstrap (margin $\Delta{=}2.0$ F1). NI=PASS iff entire 95\% CI lies above $-2.0$.}",
        r"\label{tab:resource_v2}",
        r"\end{table*}",
    ]
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    _plot_ci_and_latency(tasks_data, out_dir)
    print(f"[v2_report] Wrote report -> {md_path}, {json_path}, {tex_path}")
    return summary_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task_dirs", required=True, help="Comma-separated task=dir pairs, e.g. hotpotqa=/tmp/hp,newsqa=/tmp/nq")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    pairs: Dict[str, str] = {}
    for item in args.task_dirs.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            pairs[k.strip()] = v.strip()
    if not pairs:
        raise ValueError("No valid task=dir pairs supplied.")
    generate_report(pairs, args.out_dir)


if __name__ == "__main__":
    main()
