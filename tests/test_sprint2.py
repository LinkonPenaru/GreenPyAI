import importlib.util
import math
import unittest

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_OPTUNA = importlib.util.find_spec("optuna") is not None
HAS_XGB = importlib.util.find_spec("xgboost") is not None
HAS_LGBM = importlib.util.find_spec("lightgbm") is not None

from src.baselines import MedianBaselineRegressor, SingleFeatureRuleRegressor
from src.evaluate import (
    compute_regression_metrics,
    compute_sensitivity_slices,
    group_bootstrap_ci,
    group_bootstrap_diff_ci,
    holm_bonferroni,
    paired_group_bootstrap_pvalue,
    r2_score_py,
    spearman_rho,
)
from src.train import get_feature_columns, transform_target


class TestBaselines(unittest.TestCase):
    def test_median_baseline(self):
        reg = MedianBaselineRegressor().fit([[1], [2], [3], [4], [5]], [1.0, 2.0, 3.0, 100.0, 200.0])
        self.assertEqual(reg.median_, 3.0)
        preds = reg.predict([[10], [20]])
        self.assertEqual(preds, [3.0, 3.0])

    def test_single_feature_rule(self):
        X = [[1.0, 99.0], [2.0, 99.0], [3.0, 99.0], [4.0, 99.0]]
        y = [3.0, 5.0, 7.0, 9.0]  # y = 2*x0 + 1
        reg = SingleFeatureRuleRegressor(feature_index=0).fit(X, y)
        preds = reg.predict([[5.0, 0.0], [6.0, 0.0]])
        self.assertAlmostEqual(preds[0], 11.0, places=6)
        self.assertAlmostEqual(preds[1], 13.0, places=6)


class TestEvaluateMatrix(unittest.TestCase):
    def test_regression_metrics_ln(self):
        raw_true = [1.0, 2.0, 4.0, 8.0, 16.0]
        yt = [math.log(e) for e in raw_true]
        yp = [math.log(e * 1.1) for e in raw_true]
        m = compute_regression_metrics(yt, yp, target_mode="ln")
        self.assertAlmostEqual(m["mae"], math.log(1.1), places=6)
        self.assertAlmostEqual(m["error_factor"], 1.1, places=6)
        self.assertAlmostEqual(m["spearman_rho"], 1.0, places=6)
        self.assertAlmostEqual(m["median_pct_error"], 10.0, places=4)
        self.assertGreater(m["r2"], 0.95)

    def test_group_bootstrap_and_holm(self):
        yt = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        yp1 = [0.1, 1.1, 1.9, 3.1, 4.0, 5.1, 5.9, 7.1]
        yp2 = [0.5, 1.8, 1.2, 3.9, 3.1, 6.0, 4.8, 8.2]
        groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]

        ci = group_bootstrap_ci(yt, yp1, groups, r2_score_py, n_boot=200, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["point"])
        self.assertLessEqual(ci["point"], ci["ci_high"])

        dci = group_bootstrap_diff_ci(yt, yp1, groups, yt, yp2, groups, r2_score_py, n_boot=200, seed=42)
        self.assertGreater(dci["point_diff"], 0.0)

        pval = paired_group_bootstrap_pvalue(yt, yp1, yp2, groups, r2_score_py, n_boot=200, seed=42)
        self.assertGreaterEqual(pval, 0.0)
        self.assertLessEqual(pval, 1.0)

        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertEqual(len(adj), 3)
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)

    def test_sensitivity_slices(self):
        raw = [3e-5, 4e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0, 100.0]
        yt = [math.log(e) for e in raw]
        yp = [y + 0.05 for y in yt]
        bts = ["For", "For", "For", "For", "For", "FunctionDef", "FunctionDef", "FunctionDef", "FunctionDef", "FunctionDef"]
        slices = compute_sensitivity_slices(yt, yp, bts, target_mode="ln")
        self.assertIn("full", slices)
        self.assertIn("floor_only_2e5_5e5", slices)
        self.assertIn("above_floor_gt_5e5", slices)
        self.assertIn("without_top_1pct", slices)
        self.assertIn("block_type_For", slices)
        self.assertIn("block_type_FunctionDef", slices)

    def test_train_helpers(self):
        self.assertEqual(len(get_feature_columns("F1_base32")), 32)
        self.assertEqual(len(get_feature_columns("F2_base32_blocktype")), 38)
        self.assertEqual(len(get_feature_columns("F3_base32_blocktype_smells")), 46)
        self.assertEqual(len(get_feature_columns("D1_time_only")), 1)
        self.assertEqual(len(get_feature_columns("D2_F3_plus_time")), 47)
        t = transform_target([1.0, math.e], target_mode="ln")
        self.assertAlmostEqual(t[0], 0.0, places=6)
        self.assertAlmostEqual(t[1], 1.0, places=6)

    @unittest.skipUnless(HAS_SKLEARN and HAS_OPTUNA, "Requires scikit-learn and optuna")
    def test_ridge_nested_tuning_smoke(self):
        import numpy as np
        from src.train import build_estimator, tune_on_train_fold

        rng = np.random.default_rng(42)
        X = rng.normal(size=(60, 5))
        y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=60)
        groups = np.repeat(np.arange(12), 5)
        params = tune_on_train_fold(X, y, groups, "ridge", n_trials=5, inner_folds=3, seed=42)
        est = build_estimator("ridge", params=params, seed=42)
        est.fit(X, y)
        preds = est.predict(X)
        self.assertEqual(len(preds), 60)


if __name__ == "__main__":
    unittest.main()
