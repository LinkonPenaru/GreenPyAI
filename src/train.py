"""
Training, 4-regime leakage ladder, and nested GroupKFold + Optuna tuning
for Track A (EnCoDe).

Designed to run on Kaggle/Colab (with scikit-learn, xgboost, lightgbm, optuna)
while keeping pure-Python feature-column and target helpers importable locally.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.baselines import MedianBaselineRegressor, SingleFeatureRuleRegressor
from src.evaluate import (
    compute_regression_metrics,
    compute_sensitivity_slices,
    group_bootstrap_ci,
    group_bootstrap_diff_ci,
    r2_score_py,
)
from src.features import BLOCK_TYPES, ENCODE_BASE_FEATURE_NAMES, SMELL_FEATURE_NAMES

FEATURE_SETS: Dict[str, List[str]] = {
    "F1_base32": list(ENCODE_BASE_FEATURE_NAMES),
    "F2_base32_blocktype": list(ENCODE_BASE_FEATURE_NAMES) + [f"block_type_{bt}" for bt in BLOCK_TYPES],
    "F3_base32_blocktype_smells": (
        list(ENCODE_BASE_FEATURE_NAMES)
        + [f"block_type_{bt}" for bt in BLOCK_TYPES]
        + list(SMELL_FEATURE_NAMES)
    ),
    # Diagnostic feature sets (never claimed as design-time predictors)
    "D1_time_only": ["energy_time_mean"],
    "D2_F3_plus_time": (
        list(ENCODE_BASE_FEATURE_NAMES)
        + [f"block_type_{bt}" for bt in BLOCK_TYPES]
        + list(SMELL_FEATURE_NAMES)
        + ["energy_time_mean"]
    ),
}

DEFAULT_SINGLE_RULES = ["code_lines", "feature_loops_count", "feature_total_nodes"]


def get_feature_columns(feature_set_name: str) -> List[str]:
    if feature_set_name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set_name {feature_set_name!r}. Choose from {sorted(FEATURE_SETS)}")
    return list(FEATURE_SETS[feature_set_name])


def transform_target(raw_energies: Sequence[float], target_mode: str = "ln") -> List[float]:
    if target_mode == "ln":
        return [math.log(max(float(e), 1e-12)) for e in raw_energies]
    if target_mode == "log1p":
        return [math.log1p(max(float(e), 0.0)) for e in raw_energies]
    if target_mode == "raw":
        return [float(e) for e in raw_energies]
    raise ValueError(f"Unsupported target_mode: {target_mode!r}")


def _require_ml_deps():
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return np, pd, Ridge, RandomForestRegressor, GroupKFold, KFold, Pipeline, StandardScaler


def build_estimator(model_name: str, params: Optional[Dict[str, Any]] = None, seed: int = 42):
    """Build a fold-safe sklearn-compatible estimator (scaling inside Pipeline for linear models)."""
    _, _, Ridge, RandomForestRegressor, _, _, Pipeline, StandardScaler = _require_ml_deps()
    p = dict(params or {})

    if model_name == "ridge":
        alpha = float(p.get("alpha", 1.0))
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])

    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 250)),
            max_depth=int(p.get("max_depth", 10)),
            min_samples_leaf=int(p.get("min_samples_leaf", 8)),
            max_features=p.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=-1,
        )

    if model_name == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=int(p.get("n_estimators", 200)),
            max_depth=int(p.get("max_depth", 5)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            min_child_weight=int(p.get("min_child_weight", 7)),
            subsample=float(p.get("subsample", 0.72)),
            colsample_bytree=float(p.get("colsample_bytree", 0.72)),
            reg_alpha=float(p.get("reg_alpha", 0.7)),
            reg_lambda=float(p.get("reg_lambda", 0.7)),
            random_state=seed,
            eval_metric="rmse",
            n_jobs=-1,
        )

    if model_name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 220)),
            num_leaves=int(p.get("num_leaves", 28)),
            max_depth=int(p.get("max_depth", 6)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            min_child_samples=int(p.get("min_child_samples", 25)),
            subsample=float(p.get("subsample", 0.75)),
            colsample_bytree=float(p.get("colsample_bytree", 0.75)),
            reg_alpha=float(p.get("reg_alpha", 0.6)),
            reg_lambda=float(p.get("reg_lambda", 0.6)),
            random_state=seed,
            verbosity=-1,
            n_jobs=-1,
        )

    raise ValueError(f"Unsupported model_name: {model_name!r}")


def _suggest_params(trial, model_name: str) -> Dict[str, Any]:
    if model_name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 120, 350, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 12, 64),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"Unsupported model_name: {model_name!r}")


def tune_on_train_fold(
    X_train,
    y_train,
    groups_train,
    model_name: str,
    n_trials: int = 30,
    inner_folds: int = 3,
    seed: int = 42,
    use_groups: bool = True,
) -> Dict[str, Any]:
    """Run Optuna hyperparameter tuning strictly inside a training fold."""
    import optuna
    from sklearn.metrics import mean_squared_error

    np, _, _, _, GroupKFold, KFold, _, _ = _require_ml_deps()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if use_groups:
        splitter = GroupKFold(n_splits=inner_folds).split(X_train, y_train, groups=groups_train)
    else:
        splitter = KFold(n_splits=inner_folds, shuffle=True, random_state=seed).split(X_train, y_train)
    fold_indices = list(splitter)

    def objective(trial) -> float:
        params = _suggest_params(trial, model_name)
        rmses: List[float] = []
        for tr_idx, va_idx in fold_indices:
            est = build_estimator(model_name, params=params, seed=seed)
            est.fit(X_train[tr_idx], y_train[tr_idx])
            preds = est.predict(X_train[va_idx])
            rmse = float(np.sqrt(mean_squared_error(y_train[va_idx], preds)))
            rmses.append(rmse)
        return float(np.mean(rmses))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def run_baselines_on_split(
    df,
    split_dict: Dict[str, Any],
    target_mode: str = "ln",
    rule_features: Sequence[str] = DEFAULT_SINGLE_RULES,
) -> List[Dict[str, Any]]:
    """Evaluate Median and 1-feature rule baselines on the locked 15% test vault."""
    raw_e = df["energy_energy_mean"].to_numpy(dtype=float)
    y_all = transform_target(raw_e, target_mode=target_mode)
    train_idx = split_dict["train_pool_indices"]
    test_idx = split_dict["test_indices"]

    y_tr = [y_all[i] for i in train_idx]
    y_te = [y_all[i] for i in test_idx]
    groups_te = df["code_name"].iloc[test_idx].tolist()

    results: List[Dict[str, Any]] = []

    med = MedianBaselineRegressor().fit(train_idx, y_tr)
    med_preds = med.predict(test_idx)
    m_med = compute_regression_metrics(y_te, med_preds, target_mode=target_mode)
    ci_med = group_bootstrap_ci(y_te, med_preds, groups_te, r2_score_py, n_boot=500, seed=split_dict["seed"])
    results.append({
        "model": "median_baseline",
        "regime": split_dict["regime"],
        "seed": split_dict["seed"],
        "target_mode": target_mode,
        **m_med,
        "r2_ci_low": ci_med["ci_low"],
        "r2_ci_high": ci_med["ci_high"],
    })

    for col in rule_features:
        if col not in df.columns:
            continue
        x_col = df[col].to_numpy(dtype=float).reshape(-1, 1)
        rule = SingleFeatureRuleRegressor(feature_index=0, feature_name=col).fit(x_col[train_idx], y_tr)
        preds = rule.predict(x_col[test_idx])
        m_rule = compute_regression_metrics(y_te, preds, target_mode=target_mode)
        ci_rule = group_bootstrap_ci(y_te, preds, groups_te, r2_score_py, n_boot=500, seed=split_dict["seed"])
        results.append({
            "model": f"rule_{col}",
            "regime": split_dict["regime"],
            "seed": split_dict["seed"],
            "target_mode": target_mode,
            **m_rule,
            "r2_ci_low": ci_rule["ci_low"],
            "r2_ci_high": ci_rule["ci_high"],
        })
    return results


def run_leakage_ladder(
    df,
    all_splits: Dict[str, Dict[int, Dict[str, Any]]],
    feature_set_name: str = "F1_base32",
    model_names: Sequence[str] = ("ridge", "random_forest", "xgboost", "lightgbm"),
    target_modes: Sequence[str] = ("log1p", "ln"),
    out_dir: Optional[str | Path] = None,
) -> Tuple[Any, Any]:
    """
    Run the 4-Regime Leakage Ladder (random -> vector_grouped -> program_grouped -> strict_grouped)
    using fixed EnCoDe-matched tree settings across all 5 seeds and both target transforms.
    Returns (ladder_df, drop_ci_df).
    """
    np, pd, _, _, _, _, _, _ = _require_ml_deps()
    feat_cols = get_feature_columns(feature_set_name)
    X_all = df[feat_cols].to_numpy(dtype=float)

    rows_out: List[Dict[str, Any]] = []
    vault_cache: Dict[Tuple[str, str, str, int], Tuple[List[float], List[float], List[str]]] = {}

    for target_mode in target_modes:
        y_all = np.array(transform_target(df["energy_energy_mean"].to_numpy(dtype=float), target_mode), dtype=float)
        for regime, seed_map in all_splits.items():
            for seed, sp in seed_map.items():
                tr_idx = sp["train_pool_indices"]
                te_idx = sp["test_indices"]
                groups_te = df["code_name"].iloc[te_idx].tolist()
                y_te_list = y_all[te_idx].tolist()

                for mname in model_names:
                    est = build_estimator(mname, params=None, seed=int(seed))
                    est.fit(X_all[tr_idx], y_all[tr_idx])
                    preds = est.predict(X_all[te_idx]).tolist()
                    metrics = compute_regression_metrics(y_te_list, preds, target_mode=target_mode)
                    ci = group_bootstrap_ci(y_te_list, preds, groups_te, r2_score_py, n_boot=500, seed=int(seed))
                    rows_out.append({
                        "target_mode": target_mode,
                        "feature_set": feature_set_name,
                        "regime": regime,
                        "seed": int(seed),
                        "model": mname,
                        **metrics,
                        "r2_ci_low": ci["ci_low"],
                        "r2_ci_high": ci["ci_high"],
                    })
                    vault_cache[(target_mode, mname, regime, int(seed))] = (y_te_list, preds, groups_te)

    # Compute Random -> Strict R^2 drop CIs
    drop_rows: List[Dict[str, Any]] = []
    if "random" in all_splits and "strict_grouped" in all_splits:
        for target_mode in target_modes:
            for mname in model_names:
                for seed in all_splits["random"]:
                    s_int = int(seed)
                    yr, pr, gr = vault_cache[(target_mode, mname, "random", s_int)]
                    ys, ps, gs = vault_cache[(target_mode, mname, "strict_grouped", s_int)]
                    dci = group_bootstrap_diff_ci(yr, pr, gr, ys, ps, gs, r2_score_py, n_boot=500, seed=s_int)
                    drop_rows.append({
                        "target_mode": target_mode,
                        "feature_set": feature_set_name,
                        "model": mname,
                        "seed": s_int,
                        "r2_drop_random_minus_strict": dci["point_diff"],
                        "ci_low": dci["ci_low"],
                        "ci_high": dci["ci_high"],
                    })

    ladder_df = pd.DataFrame(rows_out)
    drop_df = pd.DataFrame(drop_rows)
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        ladder_df.to_csv(od / f"leakage_ladder_{feature_set_name}.csv", index=False)
        drop_df.to_csv(od / f"leakage_drop_ci_{feature_set_name}.csv", index=False)
    return ladder_df, drop_df


def run_nested_cv_experiment(
    df,
    regime_splits: Dict[int, Dict[str, Any]],
    feature_set_name: str,
    model_names: Sequence[str] = ("ridge", "random_forest", "xgboost", "lightgbm"),
    target_mode: str = "ln",
    n_trials: int = 30,
    inner_folds: int = 3,
    out_dir: Optional[str | Path] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Run Nested 5-Fold GroupKFold (outer) x 3-Fold GroupKFold (inner Optuna tuning)
    across all seeds, plus final refit on the 85% train pool evaluated on the
    locked 15% test vault.
    """
    np, pd, _, _, _, _, _, _ = _require_ml_deps()
    feat_cols = get_feature_columns(feature_set_name)
    X_all = df[feat_cols].to_numpy(dtype=float)
    y_all = np.array(transform_target(df["energy_energy_mean"].to_numpy(dtype=float), target_mode), dtype=float)
    groups_all = df["code_name"].to_numpy()
    block_types_all = df["block_type"].tolist()

    oof_records: List[Dict[str, Any]] = []
    vault_records: List[Dict[str, Any]] = []
    best_params_log: Dict[str, Any] = {}
    sensitivity_records: List[Dict[str, Any]] = []

    for seed, sp in regime_splits.items():
        s_int = int(seed)
        use_groups = sp["regime"] != "random"
        train_pool_idx = sp["train_pool_indices"]
        test_vault_idx = sp["test_indices"]
        groups_vault = [str(groups_all[i]) for i in test_vault_idx]
        bt_vault = [str(block_types_all[i]) for i in test_vault_idx]
        y_vault = y_all[test_vault_idx].tolist()

        for mname in model_names:
            fold_params: List[Dict[str, Any]] = []
            oof_y: List[float] = []
            oof_p: List[float] = []
            oof_g: List[str] = []

            for fold_info in sp["folds"]:
                tr_idx = fold_info["train_indices"]
                va_idx = fold_info["val_indices"]
                params = tune_on_train_fold(
                    X_all[tr_idx],
                    y_all[tr_idx],
                    groups_all[tr_idx],
                    model_name=mname,
                    n_trials=n_trials,
                    inner_folds=inner_folds,
                    seed=s_int + int(fold_info["fold"]),
                    use_groups=use_groups,
                )
                fold_params.append(params)
                est = build_estimator(mname, params=params, seed=s_int)
                est.fit(X_all[tr_idx], y_all[tr_idx])
                preds_va = est.predict(X_all[va_idx]).tolist()
                oof_y.extend(y_all[va_idx].tolist())
                oof_p.extend(preds_va)
                oof_g.extend([str(groups_all[i]) for i in va_idx])

            oof_m = compute_regression_metrics(oof_y, oof_p, target_mode=target_mode)
            oof_records.append({
                "feature_set": feature_set_name,
                "regime": sp["regime"],
                "seed": s_int,
                "model": mname,
                "eval_split": "outer_oof",
                **oof_m,
            })

            # Tune once on full 85% train pool for the final locked 15% test-vault evaluation
            vault_params = tune_on_train_fold(
                X_all[train_pool_idx],
                y_all[train_pool_idx],
                groups_all[train_pool_idx],
                model_name=mname,
                n_trials=n_trials,
                inner_folds=inner_folds,
                seed=s_int,
                use_groups=use_groups,
            )
            best_params_log[f"{feature_set_name}|{sp['regime']}|seed{s_int}|{mname}"] = {
                "vault_params": vault_params,
                "outer_fold_params": fold_params,
            }

            final_est = build_estimator(mname, params=vault_params, seed=s_int)
            final_est.fit(X_all[train_pool_idx], y_all[train_pool_idx])
            vault_preds = final_est.predict(X_all[test_vault_idx]).tolist()

            vm = compute_regression_metrics(y_vault, vault_preds, target_mode=target_mode)
            vci = group_bootstrap_ci(y_vault, vault_preds, groups_vault, r2_score_py, n_boot=500, seed=s_int)
            vault_records.append({
                "feature_set": feature_set_name,
                "regime": sp["regime"],
                "seed": s_int,
                "model": mname,
                "eval_split": "locked_test_vault",
                **vm,
                "r2_ci_low": vci["ci_low"],
                "r2_ci_high": vci["ci_high"],
            })

            slices = compute_sensitivity_slices(y_vault, vault_preds, bt_vault, target_mode=target_mode)
            for sname, sm in slices.items():
                sensitivity_records.append({
                    "feature_set": feature_set_name,
                    "regime": sp["regime"],
                    "seed": s_int,
                    "model": mname,
                    "slice": sname,
                    **sm,
                })

            if out_dir is not None:
                pred_dir = Path(out_dir) / "predictions"
                pred_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "row_index": test_vault_idx,
                    "code_name": groups_vault,
                    "block_type": bt_vault,
                    "y_true": y_vault,
                    "y_pred": vault_preds,
                }).to_csv(
                    pred_dir / f"vault_{feature_set_name}_{sp['regime']}_{mname}_seed{s_int}.csv",
                    index=False,
                )

    oof_df = pd.DataFrame(oof_records)
    vault_df = pd.DataFrame(vault_records)
    sens_df = pd.DataFrame(sensitivity_records)

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(od / f"oof_metrics_{feature_set_name}.csv", index=False)
        vault_df.to_csv(od / f"vault_metrics_{feature_set_name}.csv", index=False)
        sens_df.to_csv(od / f"sensitivities_{feature_set_name}.csv", index=False)
        with open(od / f"best_params_{feature_set_name}.json", "w", encoding="utf-8") as f:
            json.dump(best_params_log, f, indent=2)

    return oof_df, vault_df, best_params_log
