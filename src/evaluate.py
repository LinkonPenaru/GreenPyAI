"""
Fixed Evaluation Matrix, whole-group bootstrap CIs, Holm-Bonferroni correction,
and sensitivity slices for Track A (EnCoDe).

Works with pure Python stdlib (math, random, statistics, collections) so all
metrics, group-bootstraps, and Holm adjustments run anywhere.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _to_floats(vals: Iterable[float]) -> List[float]:
    return [float(v) for v in vals]


def _rankdata(vals: Sequence[float]) -> List[float]:
    """Average-tie ranking (1-based) for Spearman rho."""
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda p: p[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Spearman rank correlation between y_true and y_pred."""
    if len(y_true) != len(y_pred) or len(y_true) < 2:
        return 0.0
    rx = _rankdata(y_true)
    ry = _rankdata(y_pred)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def r2_score_py(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination R^2."""
    n = len(y_true)
    if n < 2:
        return 0.0
    mean_y = sum(y_true) / n
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    if ss_tot == 0.0:
        return 0.0
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_tot)


def inverse_target(vals: Sequence[float], target_mode: str = "ln") -> List[float]:
    """Convert transformed predictions/targets back to raw Joules."""
    if target_mode == "ln":
        return [math.exp(min(max(v, -50.0), 50.0)) for v in vals]
    if target_mode == "log1p":
        return [max(math.expm1(min(max(v, -20.0), 50.0)), 1e-12) for v in vals]
    if target_mode == "raw":
        return list(vals)
    raise ValueError(f"Unsupported target_mode: {target_mode!r}")


def compute_regression_metrics(
    y_true_t: Sequence[float],
    y_pred_t: Sequence[float],
    target_mode: str = "ln",
) -> Dict[str, float]:
    """
    Compute the full Track A Fixed Evaluation Matrix:
    - r2, rmse, mae on the transformed target (ln(E) or log1p(E))
    - error_factor: exp(mae) on ln(E) (NaN for non-ln targets)
    - spearman_rho: rank correlation on raw Joules (invariant to monotonic transforms)
    - median_pct_error: median |E_hat - E| / E * 100
    - raw_mae_joules: MAE in raw Joules
    """
    yt = _to_floats(y_true_t)
    yp = _to_floats(y_pred_t)
    n = len(yt)
    if n != len(yp) or n == 0:
        raise ValueError("y_true_t and y_pred_t must be non-empty and equal length.")

    errs = [p - t for t, p in zip(yt, yp)]
    mae_t = sum(abs(e) for e in errs) / n
    rmse_t = math.sqrt(sum(e * e for e in errs) / n)
    r2_t = r2_score_py(yt, yp)

    raw_true = inverse_target(yt, target_mode=target_mode)
    raw_pred = inverse_target(yp, target_mode=target_mode)

    raw_mae = sum(abs(p - t) for t, p in zip(raw_true, raw_pred)) / n
    pct_errors = [
        (abs(p - t) / t) * 100.0 if t > 0 else 0.0
        for t, p in zip(raw_true, raw_pred)
    ]
    med_pct_err = float(statistics.median(pct_errors))
    rho = spearman_rho(raw_true, raw_pred)
    err_factor = math.exp(mae_t) if target_mode == "ln" else float("nan")

    return {
        "n": float(n),
        "r2": r2_t,
        "rmse": rmse_t,
        "mae": mae_t,
        "error_factor": err_factor,
        "spearman_rho": rho,
        "median_pct_error": med_pct_err,
        "raw_mae_joules": raw_mae,
    }


def group_bootstrap_ci(
    y_true_t: Sequence[float],
    y_pred_t: Sequence[float],
    groups: Sequence[str],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Bootstrap whole groups (programs/problems), never individual rows,
    returning point estimate and (1 - alpha) percentile confidence interval.
    """
    if not (len(y_true_t) == len(y_pred_t) == len(groups)) or not groups:
        raise ValueError("Inputs must be non-empty and have matching lengths.")

    group_to_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        group_to_idx[str(g)].append(idx)

    unique_groups = sorted(group_to_idx.keys())
    k = len(unique_groups)
    rng = random.Random(seed)

    point = float(metric_fn(y_true_t, y_pred_t))
    boot_vals: List[float] = []
    for _ in range(n_boot):
        sampled_groups = [unique_groups[rng.randrange(k)] for _ in range(k)]
        yt_b: List[float] = []
        yp_b: List[float] = []
        for g in sampled_groups:
            for idx in group_to_idx[g]:
                yt_b.append(float(y_true_t[idx]))
                yp_b.append(float(y_pred_t[idx]))
        boot_vals.append(float(metric_fn(yt_b, yp_b)))

    boot_vals.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {
        "point": point,
        "ci_low": boot_vals[lo_idx],
        "ci_high": boot_vals[hi_idx],
        "std": statistics.pstdev(boot_vals) if len(boot_vals) > 1 else 0.0,
    }


def group_bootstrap_diff_ci(
    y_true_a: Sequence[float],
    y_pred_a: Sequence[float],
    groups_a: Sequence[str],
    y_true_b: Sequence[float],
    y_pred_b: Sequence[float],
    groups_b: Sequence[str],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Independent two-sample whole-group bootstrap CI for (metric_A - metric_B),
    e.g., Random-split R^2 minus Strict-grouped R^2.
    """
    ga: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups_a):
        ga[str(g)].append(i)
    gb: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups_b):
        gb[str(g)].append(i)

    ua = sorted(ga.keys())
    ub = sorted(gb.keys())
    rng = random.Random(seed)
    point = float(metric_fn(y_true_a, y_pred_a)) - float(metric_fn(y_true_b, y_pred_b))

    diffs: List[float] = []
    for _ in range(n_boot):
        sa = [ua[rng.randrange(len(ua))] for _ in range(len(ua))]
        sb = [ub[rng.randrange(len(ub))] for _ in range(len(ub))]
        yta, ypa = [], []
        for g in sa:
            for idx in ga[g]:
                yta.append(float(y_true_a[idx]))
                ypa.append(float(y_pred_a[idx]))
        ytb, ypb = [], []
        for g in sb:
            for idx in gb[g]:
                ytb.append(float(y_true_b[idx]))
                ypb.append(float(y_pred_b[idx]))
        diffs.append(float(metric_fn(yta, ypa)) - float(metric_fn(ytb, ypb)))

    diffs.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {
        "point_diff": point,
        "ci_low": diffs[lo_idx],
        "ci_high": diffs[hi_idx],
    }


def paired_group_bootstrap_pvalue(
    y_true: Sequence[float],
    y_pred_1: Sequence[float],
    y_pred_2: Sequence[float],
    groups: Sequence[str],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> float:
    """
    Two-sided paired group-bootstrap p-value testing H0: metric(1) == metric(2)
    on identical test groups.
    """
    gmap: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        gmap[str(g)].append(i)
    ug = sorted(gmap.keys())
    k = len(ug)
    rng = random.Random(seed)

    diffs: List[float] = []
    for _ in range(n_boot):
        sampled = [ug[rng.randrange(k)] for _ in range(k)]
        yt, yp1, yp2 = [], [], []
        for g in sampled:
            for idx in gmap[g]:
                yt.append(float(y_true[idx]))
                yp1.append(float(y_pred_1[idx]))
                yp2.append(float(y_pred_2[idx]))
        diffs.append(float(metric_fn(yt, yp1)) - float(metric_fn(yt, yp2)))

    p_le = sum(1 for d in diffs if d <= 0.0) / n_boot
    p_ge = sum(1 for d in diffs if d >= 0.0) / n_boot
    return min(1.0, 2.0 * min(p_le, p_ge))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = (m - rank) * float(p_values[orig_idx])
        running_max = max(running_max, val)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def compute_sensitivity_slices(
    y_true_t: Sequence[float],
    y_pred_t: Sequence[float],
    block_types: Sequence[str],
    target_mode: str = "ln",
) -> Dict[str, Dict[str, float]]:
    """
    Compute Track A sensitivity slices:
    - full
    - floor_only ([2e-5, 5e-5] J)
    - above_floor (> 5e-5 J)
    - without_top_1pct
    - per block_type (for types with >= 5 samples)
    """
    raw_true = inverse_target(y_true_t, target_mode=target_mode)
    n = len(raw_true)
    sorted_raw = sorted(raw_true)
    top1_cutoff = sorted_raw[max(0, int(math.floor(0.99 * n)) - 1)]

    slices: Dict[str, List[int]] = {
        "full": list(range(n)),
        "floor_only_2e5_5e5": [i for i, e in enumerate(raw_true) if 2e-5 <= e <= 5e-5],
        "above_floor_gt_5e5": [i for i, e in enumerate(raw_true) if e > 5e-5],
        "without_top_1pct": [i for i, e in enumerate(raw_true) if e <= top1_cutoff],
    }

    by_bt: Dict[str, List[int]] = defaultdict(list)
    for i, bt in enumerate(block_types):
        by_bt[str(bt)].append(i)
    for bt, idxs in sorted(by_bt.items()):
        if len(idxs) >= 5:
            slices[f"block_type_{bt}"] = idxs

    out: Dict[str, Dict[str, float]] = {}
    for name, idxs in slices.items():
        if len(idxs) < 2:
            continue
        yt_s = [y_true_t[i] for i in idxs]
        yp_s = [y_pred_t[i] for i in idxs]
        out[name] = compute_regression_metrics(yt_s, yp_s, target_mode=target_mode)
    return out
