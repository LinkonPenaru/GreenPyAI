"""
Explainability, correlated-feature clustering, stability auditing,
one-family-at-a-time ablation, and failure-case extraction for Track A (EnCoDe).

Core clustering, Kendall's tau, Top-k overlap, stability matrix, and failure-case
utilities use pure Python stdlib so they run and pass tests anywhere.
TreeSHAP, Group Permutation, and Ablation functions run with numpy/pandas/shap.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.evaluate import compute_regression_metrics, inverse_target, r2_score_py, spearman_rho
from src.features import BLOCK_TYPES, ENCODE_BASE_FEATURE_NAMES, SMELL_FEATURE_NAMES

SEMANTIC_FAMILIES: Dict[str, List[str]] = {
    "ast_size_halstead": [
        "feature_total_nodes",
        "feature_unique_node_types",
        "feature_max_depth",
        "feature_avg_depth",
        "feature_depth_variance",
        "feature_avg_branching_factor",
        "feature_max_branching_factor",
        "feature_leaves_to_nodes_ratio",
        "feature_vocabulary_size",
        "feature_program_length",
        "feature_program_volume",
        "feature_program_difficulty",
        "feature_program_effort",
    ],
    "complexity": [
        "feature_cyclomatic_complexity",
        "feature_cognitive_complexity",
        "feature_nesting_complexity",
        "feature_control_flow_complexity",
    ],
    "control_structures": [
        "feature_loops_count",
        "feature_conditionals_count",
        "feature_functions_count",
        "feature_try_blocks_count",
    ],
    "densities_entropies": [
        "feature_operator_density",
        "feature_literal_density",
        "feature_call_density",
        "feature_variable_density",
        "feature_attribute_density",
        "feature_node_type_entropy",
        "feature_operator_entropy",
        "feature_variable_entropy",
        "feature_unique_variables",
        "feature_unique_operators",
        "feature_unique_functions",
    ],
    "block_type": [f"block_type_{bt}" for bt in BLOCK_TYPES],
    "python_smells": list(SMELL_FEATURE_NAMES),
}


def get_semantic_families_for_cols(feature_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Filter SEMANTIC_FAMILIES down to columns present in feature_cols."""
    col_set = set(feature_cols)
    out: Dict[str, List[str]] = {}
    covered = set()
    for fam, cols in SEMANTIC_FAMILIES.items():
        present = [c for c in cols if c in col_set]
        if present:
            out[fam] = present
            covered.update(present)
    leftover = [c for c in feature_cols if c not in covered]
    if leftover:
        out["other"] = leftover
    return out


def _extract_column_matrix(data, feature_cols: Sequence[str]) -> Dict[str, List[float]]:
    if hasattr(data, "columns"):
        return {c: [float(v) for v in data[c].tolist()] for c in feature_cols}
    rows = list(data)
    return {c: [float(r[c]) for r in rows] for c in feature_cols}


def cluster_correlated_features(
    data,
    feature_cols: Sequence[str],
    threshold: float = 0.95,
) -> Dict[str, Any]:
    """
    Compute pairwise Spearman correlation across feature_cols on training data
    and cluster pairs with |rho| > threshold via connected components.

    Returns dict with:
    - threshold
    - high_corr_pairs: list of (feat_a, feat_b, rho)
    - clusters: ordered dict mapping cluster_name -> list of member feature names
    - feature_to_cluster: mapping feature_name -> cluster_name
    """
    col_vecs = _extract_column_matrix(data, feature_cols)
    cols = list(feature_cols)
    n_cols = len(cols)

    parent = list(range(n_cols))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    high_pairs: List[Tuple[str, str, float]] = []
    for i in range(n_cols):
        vi = col_vecs[cols[i]]
        for j in range(i + 1, n_cols):
            vj = col_vecs[cols[j]]
            rho = spearman_rho(vi, vj)
            if abs(rho) > threshold:
                union(i, j)
                high_pairs.append((cols[i], cols[j], float(rho)))

    comps: Dict[int, List[str]] = defaultdict(list)
    for i, c in enumerate(cols):
        comps[find(i)].append(c)

    clusters: Dict[str, List[str]] = {}
    feature_to_cluster: Dict[str, str] = {}
    for cid, members in enumerate(sorted(comps.values(), key=lambda m: cols.index(m[0]))):
        rep = members[0].replace("feature_", "").replace("smell_", "")
        cname = f"cluster_{cid:02d}_{rep}" if len(members) > 1 else members[0]
        clusters[cname] = members
        for m in members:
            feature_to_cluster[m] = cname

    return {
        "threshold": threshold,
        "num_features": n_cols,
        "num_clusters": len(clusters),
        "high_corr_pairs": high_pairs,
        "clusters": clusters,
        "feature_to_cluster": feature_to_cluster,
    }


def kendall_tau(scores_a: Dict[str, float], scores_b: Dict[str, float]) -> float:
    """
    Compute Kendall's tau-b rank correlation between two importance dictionaries
    over their shared keys.
    """
    keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    n = len(keys)
    if n < 2:
        return 0.0

    va = [float(scores_a[k]) for k in keys]
    vb = [float(scores_b[k]) for k in keys]

    concordant = 0
    discordant = 0
    ties_a = 0
    ties_b = 0

    for i in range(n):
        for j in range(i + 1, n):
            da = va[i] - va[j]
            db = vb[i] - vb[j]
            if da == 0.0 and db == 0.0:
                continue
            elif da == 0.0:
                ties_a += 1
            elif db == 0.0:
                ties_b += 1
            elif da * db > 0.0:
                concordant += 1
            else:
                discordant += 1

    denom = math.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    if denom == 0.0:
        return 0.0
    return (concordant - discordant) / denom


def top_k_overlap(scores_a: Dict[str, float], scores_b: Dict[str, float], k: int = 5) -> float:
    """Fraction of overlap between the top-k highest-scoring keys in A and B."""
    if k <= 0 or not scores_a or not scores_b:
        return 0.0
    eff_k = min(k, len(scores_a), len(scores_b))
    top_a = {name for name, _ in sorted(scores_a.items(), key=lambda kv: (-kv[1], kv[0]))[:eff_k]}
    top_b = {name for name, _ in sorted(scores_b.items(), key=lambda kv: (-kv[1], kv[0]))[:eff_k]}
    return len(top_a & top_b) / float(eff_k)


def compute_stability_matrix(
    records: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compute explanation stability across:
    1. across_models (same regime & seed, different model)
    2. across_seeds (same regime & model, different seed)
    3. across_splits (same model & seed, random vs strict_grouped)

    Each record must contain: {"regime", "seed", "model", "level", "scores"}
    where "level" is e.g. "ungrouped", "corr_clusters", or "semantic_families".
    """
    by_level: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_level[rec["level"]].append(rec)

    pairwise_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for level, items in sorted(by_level.items()):
        # Group buckets
        def _compare_pair(comp_type: str, r1: Dict[str, Any], r2: Dict[str, Any]) -> None:
            tau = kendall_tau(r1["scores"], r2["scores"])
            ov = top_k_overlap(r1["scores"], r2["scores"], k=top_k)
            pairwise_rows.append({
                "level": level,
                "comparison_type": comp_type,
                "regime_a": r1["regime"],
                "seed_a": r1["seed"],
                "model_a": r1["model"],
                "regime_b": r2["regime"],
                "seed_b": r2["seed"],
                "model_b": r2["model"],
                "kendall_tau": tau,
                f"top_{top_k}_overlap": ov,
            })

        # 1. Across models (same regime & seed)
        by_rs = defaultdict(list)
        for it in items:
            by_rs[(it["regime"], it["seed"])].append(it)
        for _, grp in sorted(by_rs.items()):
            grp = sorted(grp, key=lambda x: x["model"])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    _compare_pair("across_models", grp[i], grp[j])

        # 2. Across seeds (same regime & model)
        by_rm = defaultdict(list)
        for it in items:
            by_rm[(it["regime"], it["model"])].append(it)
        for _, grp in sorted(by_rm.items()):
            grp = sorted(grp, key=lambda x: x["seed"])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    _compare_pair("across_seeds", grp[i], grp[j])

        # 3. Across splits (same model & seed)
        by_ms = defaultdict(list)
        for it in items:
            by_ms[(it["model"], it["seed"])].append(it)
        for _, grp in sorted(by_ms.items()):
            grp = sorted(grp, key=lambda x: x["regime"])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    _compare_pair("across_splits", grp[i], grp[j])

    # Aggregate summary
    agg: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for pr in pairwise_rows:
        agg[(pr["level"], pr["comparison_type"])].append(pr)

    ov_key = f"top_{top_k}_overlap"
    for (level, comp_type), grp in sorted(agg.items()):
        taus = [g["kendall_tau"] for g in grp]
        ovs = [g[ov_key] for g in grp]
        summary_rows.append({
            "level": level,
            "comparison_type": comp_type,
            "n_pairs": len(grp),
            "kendall_tau_mean": sum(taus) / len(taus),
            "kendall_tau_min": min(taus),
            "kendall_tau_max": max(taus),
            f"top_{top_k}_overlap_mean": sum(ovs) / len(ovs),
        })

    return {"pairwise": pairwise_rows, "summary": summary_rows}


def compute_treeshap_importance(
    estimator,
    X_eval,
    feature_cols: Sequence[str],
    corr_clusters: Dict[str, List[str]],
    semantic_families: Dict[str, List[str]],
) -> Dict[str, Dict[str, float]]:
    """
    Compute held-out TreeSHAP importances at three levels:
    - ungrouped: mean(|SHAP_j|) per feature
    - corr_clusters: mean(|sum_{j in C} SHAP_j|) per correlated cluster
      (summing signed SHAP values inside a cluster before abs() cancels twin splitting)
    - semantic_families: mean(|sum_{j in F} SHAP_j|) per semantic family
    """
    import numpy as np
    import shap

    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_eval)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_arr = np.asarray(shap_vals, dtype=float)
    col_idx = {c: i for i, c in enumerate(feature_cols)}

    ungrouped = {
        c: float(np.mean(np.abs(shap_arr[:, col_idx[c]])))
        for c in feature_cols
    }
    cluster_scores = {
        cname: float(np.mean(np.abs(np.sum(shap_arr[:, [col_idx[m] for m in members]], axis=1))))
        for cname, members in corr_clusters.items()
    }
    family_scores = {
        fname: float(np.mean(np.abs(np.sum(shap_arr[:, [col_idx[m] for m in members]], axis=1))))
        for fname, members in semantic_families.items()
    }

    return {
        "ungrouped": ungrouped,
        "corr_clusters": cluster_scores,
        "semantic_families": family_scores,
    }


def compute_group_permutation_importance(
    estimator,
    X_eval,
    y_eval: Sequence[float],
    feature_cols: Sequence[str],
    groups: Dict[str, List[str]],
    n_repeats: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Permute all columns belonging to each group simultaneously on held-out data
    and return mean R^2 drop (baseline_R2 - permuted_R2).
    """
    import numpy as np

    X_arr = np.asarray(X_eval, dtype=float)
    y_list = [float(v) for v in y_eval]
    base_preds = estimator.predict(X_arr).tolist()
    base_r2 = r2_score_py(y_list, base_preds)

    col_idx = {c: i for i, c in enumerate(feature_cols)}
    rng = np.random.default_rng(seed)
    n_rows = X_arr.shape[0]
    drops: Dict[str, float] = {}

    for gname, members in groups.items():
        idxs = [col_idx[m] for m in members if m in col_idx]
        if not idxs:
            continue
        rep_drops: List[float] = []
        X_work = X_arr.copy()
        for _ in range(n_repeats):
            perm = rng.permutation(n_rows)
            for ci in idxs:
                X_work[:, ci] = X_arr[perm, ci]
            perm_preds = estimator.predict(X_work).tolist()
            rep_drops.append(base_r2 - r2_score_py(y_list, perm_preds))
            for ci in idxs:
                X_work[:, ci] = X_arr[:, ci]
        drops[gname] = float(sum(rep_drops) / len(rep_drops))

    return drops


def run_family_ablation(
    df,
    regime_splits: Dict[int, Dict[str, Any]],
    feature_cols: Sequence[str],
    best_params_map: Optional[Dict[str, Any]] = None,
    model_names: Sequence[str] = ("random_forest", "xgboost", "lightgbm"),
    target_mode: str = "ln",
    out_dir: Optional[str | Path] = None,
):
    """
    One-family-at-a-time ablation on the 85% train pool -> locked 15% test vault
    (or outer folds) to measure delta R^2 and delta MAE when removing each family.
    """
    import numpy as np
    import pandas as pd
    from src.train import build_estimator, transform_target

    families = get_semantic_families_for_cols(feature_cols)
    y_all = np.array(transform_target(df["energy_energy_mean"].to_numpy(dtype=float), target_mode), dtype=float)
    ablation_rows: List[Dict[str, Any]] = []

    for seed, sp in regime_splits.items():
        s_int = int(seed)
        tr_idx = sp["train_pool_indices"]
        te_idx = sp["test_indices"]
        y_te = y_all[te_idx].tolist()

        for mname in model_names:
            params = None
            if best_params_map is not None:
                key = f"F3_base32_blocktype_smells|{sp['regime']}|seed{s_int}|{mname}"
                if key in best_params_map:
                    params = best_params_map[key].get("vault_params")

            # Full model
            X_full = df[list(feature_cols)].to_numpy(dtype=float)
            est_full = build_estimator(mname, params=params, seed=s_int)
            est_full.fit(X_full[tr_idx], y_all[tr_idx])
            m_full = compute_regression_metrics(y_te, est_full.predict(X_full[te_idx]).tolist(), target_mode=target_mode)
            ablation_rows.append({
                "regime": sp["regime"],
                "seed": s_int,
                "model": mname,
                "dropped_family": "none_full",
                **m_full,
                "delta_r2": 0.0,
                "delta_mae": 0.0,
            })

            for fname, fcols in families.items():
                kept = [c for c in feature_cols if c not in set(fcols)]
                if not kept:
                    continue
                X_sub = df[kept].to_numpy(dtype=float)
                est_sub = build_estimator(mname, params=params, seed=s_int)
                est_sub.fit(X_sub[tr_idx], y_all[tr_idx])
                m_sub = compute_regression_metrics(y_te, est_sub.predict(X_sub[te_idx]).tolist(), target_mode=target_mode)
                ablation_rows.append({
                    "regime": sp["regime"],
                    "seed": s_int,
                    "model": mname,
                    "dropped_family": fname,
                    **m_sub,
                    "delta_r2": m_sub["r2"] - m_full["r2"],
                    "delta_mae": m_sub["mae"] - m_full["mae"],
                })

    abl_df = pd.DataFrame(ablation_rows)
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        abl_df.to_csv(od / "family_ablation.csv", index=False)
    return abl_df


def extract_failure_cases(
    raw_rows: Sequence[Dict[str, Any]],
    row_indices: Sequence[int],
    y_true: Sequence[float],
    y_pred: Sequence[float],
    code_dir: str | Path,
    top_k: int = 10,
    target_mode: str = "ln",
    out_md_path: Optional[str | Path] = None,
    out_csv_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """
    Identify the top_k largest absolute errors on held-out/test predictions and
    attach the corresponding Python source snippets for qualitative error analysis.
    """
    raw_true_j = inverse_target(y_true, target_mode=target_mode)
    raw_pred_j = inverse_target(y_pred, target_mode=target_mode)

    scored = []
    for pos, ridx in enumerate(row_indices):
        abs_err = abs(float(y_pred[pos]) - float(y_true[pos]))
        scored.append((abs_err, pos, int(ridx)))
    scored.sort(key=lambda t: -t[0])

    cdir = Path(code_dir)
    cases: List[Dict[str, Any]] = []
    for rank, (abs_err, pos, ridx) in enumerate(scored[:top_k], start=1):
        row = raw_rows[ridx]
        cn = str(row["code_name"])
        sl = int(row["start_line"])
        el = int(row["end_line"])
        src_path = cdir / f"{cn}.py"
        snippet = ""
        if src_path.exists():
            lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()
            snippet = "\n".join(lines[max(0, sl - 1) : min(len(lines), el)])

        cases.append({
            "rank": rank,
            "row_index": ridx,
            "code_name": cn,
            "block_id": str(row.get("block_id", "")),
            "block_type": str(row.get("block_type", "")),
            "start_line": sl,
            "end_line": el,
            "y_true": float(y_true[pos]),
            "y_pred": float(y_pred[pos]),
            "abs_err_target": abs_err,
            "error_factor": math.exp(abs_err) if target_mode == "ln" else float("nan"),
            "true_joules": raw_true_j[pos],
            "pred_joules": raw_pred_j[pos],
            "snippet": snippet,
        })

    if out_csv_path is not None:
        p = Path(out_csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [k for k in cases[0].keys() if k != "snippet"] if cases else []
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for c in cases:
                writer.writerow({k: c[k] for k in fieldnames})

    if out_md_path is not None:
        p = Path(out_md_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        md_lines = ["# Track A Failure Case Studies (Top Confident-and-Wrong Blocks)\n"]
        for c in cases:
            md_lines.append(
                f"## #{c['rank']}: `{c['code_name']}` — `{c['block_id']}` ({c['block_type']})\n"
                f"- **Target (`{target_mode}`):** true=`{c['y_true']:.4f}`, pred=`{c['y_pred']:.4f}`, "
                f"|err|=`{c['abs_err_target']:.4f}` (factor `{c['error_factor']:.2f}x`)\n"
                f"- **Joules:** true=`{c['true_joules']:.6g} J`, pred=`{c['pred_joules']:.6g} J`\n"
                f"```python\n{c['snippet']}\n```\n"
            )
        p.write_text("\n".join(md_lines), encoding="utf-8")

    return cases
