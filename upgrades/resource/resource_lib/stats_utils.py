# -*- coding: utf-8 -*-
"""
Pure-Python statistical evaluation utilities for non-inferiority testing
("less resources, no loss in quality" beyond a pre-registered margin).

No numpy/torch dependency so unit tests run anywhere.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

NON_INFERIORITY_MARGIN_F1 = 2.0  # Pre-registered margin in F1 percentage points


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile q in [0, 1] on a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_cluster_bootstrap(
    base_scores: Sequence[float],
    comp_scores: Sequence[float],
    groups: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    margin: float = NON_INFERIORITY_MARGIN_F1,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired cluster bootstrap comparing `comp_scores` minus `base_scores`.

    - Scores are expected on the [0, 1] scale and are converted to percentage points (* 100).
    - When `groups` is provided (e.g. passage IDs on NewsQA), questions sharing a passage
      are resampled together as one cluster so correlated items do not understate variance.
    - Non-inferiority passes iff the entire 95% CI lies strictly above `-margin`:
          ci_95_low_pct > -margin
    """
    if len(base_scores) != len(comp_scores):
        raise ValueError(f"Score length mismatch: base={len(base_scores)} vs comp={len(comp_scores)}")
    n_q = len(base_scores)
    if n_q == 0:
        raise ValueError("Cannot run bootstrap on empty score lists.")
    if groups is not None and len(groups) != n_q:
        raise ValueError(f"Groups length mismatch: groups={len(groups)} vs scores={n_q}")

    diffs = [(float(c) - float(b)) * 100.0 for b, c in zip(base_scores, comp_scores)]
    base_mean = (sum(float(b) for b in base_scores) / n_q) * 100.0
    comp_mean = (sum(float(c) for c in comp_scores) / n_q) * 100.0
    diff_mean = sum(diffs) / n_q

    # Group diffs into clusters (1 item per cluster if groups is None)
    if groups is None:
        cluster_sums = list(diffs)
        cluster_counts = [1] * n_q
    else:
        cs: Dict[str, float] = defaultdict(float)
        cc: Dict[str, int] = defaultdict(int)
        for g, d in zip(groups, diffs):
            gk = str(g)
            cs[gk] += d
            cc[gk] += 1
        keys = sorted(cs.keys())
        cluster_sums = [cs[k] for k in keys]
        cluster_counts = [cc[k] for k in keys]

    n_c = len(cluster_sums)
    rng = random.Random(int(seed))
    boot_means: List[float] = []
    le_neg_margin = 0
    le_zero = 0
    ge_zero = 0
    neg_margin = -abs(float(margin))

    for _ in range(int(n_boot)):
        tot_sum = 0.0
        tot_cnt = 0
        for _c in range(n_c):
            idx = rng.randrange(n_c)
            tot_sum += cluster_sums[idx]
            tot_cnt += cluster_counts[idx]
        m = tot_sum / tot_cnt
        boot_means.append(m)
        if m <= neg_margin:
            le_neg_margin += 1
        if m <= 0.0:
            le_zero += 1
        if m >= 0.0:
            ge_zero += 1

    boot_means.sort()
    b_mean = sum(boot_means) / len(boot_means)
    var = sum((x - b_mean) ** 2 for x in boot_means) / max(len(boot_means) - 1, 1)
    se = math.sqrt(var)
    ci_low = _percentile(boot_means, 0.025)
    ci_high = _percentile(boot_means, 0.975)

    p_non_inf = le_neg_margin / len(boot_means)
    p_two_sided = min(1.0, 2.0 * min(le_zero, ge_zero) / len(boot_means))
    non_inferior = bool(ci_low > neg_margin)

    return {
        "n_questions": int(n_q),
        "n_clusters": int(n_c),
        "n_boot": int(n_boot),
        "margin_f1_pct": round(abs(float(margin)), 4),
        "base_mean_pct": round(base_mean, 4),
        "comp_mean_pct": round(comp_mean, 4),
        "diff_mean_pct": round(diff_mean, 4),
        "se_pct": round(se, 4),
        "ci_95_low_pct": round(ci_low, 4),
        "ci_95_high_pct": round(ci_high, 4),
        "p_non_inferiority": round(p_non_inf, 5),
        "p_two_sided": round(p_two_sided, 5),
        "non_inferior": non_inferior,
        "verdict": "PASS_NON_INFERIOR" if non_inferior else "FAIL_REPORT_TRADEOFF",
    }


def format_ci_claim(
    dataset_name: str,
    stats: Dict[str, Any],
    calls_reduction_pct: float,
    latency_speedup: Optional[float] = None,
) -> str:
    """
    Generate strictly honest academic wording that only claims non-inferiority when
    the entire 95% paired cluster bootstrap CI lies above -margin.
    """
    d_mean = float(stats["diff_mean_pct"])
    lo = float(stats["ci_95_low_pct"])
    hi = float(stats["ci_95_high_pct"])
    margin = float(stats["margin_f1_pct"])
    n_q = int(stats["n_questions"])
    cost_part = f"{calls_reduction_pct:.1f}% fewer LLM calls"
    if latency_speedup is not None and latency_speedup > 0:
        cost_part += f" and {latency_speedup:.2f}x measured wall-clock speedup"

    if stats.get("non_inferior"):
        return (
            f"On {dataset_name} (n={n_q}), the frozen compressed system achieves {cost_part} "
            f"and is non-inferior to the baseline at margin Δ={margin:.1f} F1 points "
            f"(ΔF1 = {d_mean:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}], p_NI = {stats['p_non_inferiority']:.4f})."
        )
    return (
        f"On {dataset_name} (n={n_q}), the frozen compressed system uses {cost_part}, "
        f"but does NOT establish non-inferiority at margin Δ={margin:.1f} F1 points "
        f"(ΔF1 = {d_mean:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}], p_NI = {stats['p_non_inferiority']:.4f}); "
        f"we report this as a cost–accuracy trade-off."
    )
