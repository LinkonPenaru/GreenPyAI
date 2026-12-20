import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

HAS_SHAP = importlib.util.find_spec("shap") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

from src.explain import (
    cluster_correlated_features,
    compute_stability_matrix,
    extract_failure_cases,
    get_semantic_families_for_cols,
    kendall_tau,
    top_k_overlap,
)
from src.train import get_feature_columns


class TestExplainCore(unittest.TestCase):
    def test_semantic_families_cover_all_f3_features(self):
        f3 = get_feature_columns("F3_base32_blocktype_smells")
        fams = get_semantic_families_for_cols(f3)
        self.assertNotIn("other", fams)
        covered = [c for cols in fams.values() for c in cols]
        self.assertEqual(len(covered), len(f3))
        self.assertEqual(set(covered), set(f3))

    def test_cluster_correlated_features(self):
        rows = [
            {"a": float(i), "b": float(i * 2 + 1), "c": float((i * 7) % 11)}
            for i in range(1, 30)
        ]
        res = cluster_correlated_features(rows, ["a", "b", "c"], threshold=0.95)
        self.assertEqual(res["num_clusters"], 2)
        self.assertEqual(res["feature_to_cluster"]["a"], res["feature_to_cluster"]["b"])
        self.assertNotEqual(res["feature_to_cluster"]["a"], res["feature_to_cluster"]["c"])

    def test_kendall_tau_and_top_k_overlap(self):
        a = {"f1": 10.0, "f2": 8.0, "f3": 6.0, "f4": 4.0, "f5": 2.0, "f6": 1.0}
        b = {"f1": 9.0, "f2": 7.0, "f3": 5.0, "f4": 3.0, "f5": 2.0, "f6": 0.5}
        c = {"f1": 1.0, "f2": 2.0, "f3": 3.0, "f4": 4.0, "f5": 5.0, "f6": 6.0}
        self.assertAlmostEqual(kendall_tau(a, b), 1.0, places=6)
        self.assertAlmostEqual(kendall_tau(a, c), -1.0, places=6)
        self.assertAlmostEqual(top_k_overlap(a, b, k=5), 1.0, places=6)
        self.assertAlmostEqual(top_k_overlap(a, c, k=3), 0.0, places=6)

    def test_compute_stability_matrix(self):
        base = {"fam1": 5.0, "fam2": 4.0, "fam3": 3.0, "fam4": 2.0, "fam5": 1.0}
        flipped = {"fam1": 1.0, "fam2": 2.0, "fam3": 3.0, "fam4": 4.0, "fam5": 5.0}
        records = [
            {"regime": "strict_grouped", "seed": 42, "model": "xgboost", "level": "semantic_families", "scores": base},
            {"regime": "strict_grouped", "seed": 42, "model": "lightgbm", "level": "semantic_families", "scores": base},
            {"regime": "strict_grouped", "seed": 101, "model": "xgboost", "level": "semantic_families", "scores": base},
            {"regime": "random", "seed": 42, "model": "xgboost", "level": "semantic_families", "scores": flipped},
        ]
        stab = compute_stability_matrix(records, top_k=3)
        summary = {(r["level"], r["comparison_type"]): r for r in stab["summary"]}
        self.assertAlmostEqual(summary[("semantic_families", "across_models")]["kendall_tau_mean"], 1.0, places=6)
        self.assertAlmostEqual(summary[("semantic_families", "across_seeds")]["kendall_tau_mean"], 1.0, places=6)
        self.assertAlmostEqual(summary[("semantic_families", "across_splits")]["kendall_tau_mean"], -1.0, places=6)

    def test_extract_failure_cases_on_encode(self):
        csv_path = Path("EnCoDe/d1/encode_dataset.csv")
        code_dir = Path("EnCoDe/d1/alpaca_18k_dataset_extracted/code")
        if not csv_path.exists():
            self.skipTest("EnCoDe dataset not present")
        with open(csv_path, encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))
        idxs = [0, 1, 2, 3, 4]
        yt = [math.log(float(raw_rows[i]["energy_energy_mean"])) for i in idxs]
        yp = [yt[0] + 3.0, yt[1], yt[2] - 1.5, yt[3] + 0.1, yt[4] + 0.2]

        with tempfile.TemporaryDirectory() as tmp:
            md_p = Path(tmp) / "failures.md"
            csv_p = Path(tmp) / "failures.csv"
            cases = extract_failure_cases(raw_rows, idxs, yt, yp, code_dir, top_k=3, out_md_path=md_p, out_csv_path=csv_p)
            self.assertEqual(len(cases), 3)
            self.assertEqual(cases[0]["row_index"], 0)
            self.assertTrue(len(cases[0]["snippet"]) > 0)
            self.assertTrue(md_p.exists() and csv_p.exists())

    @unittest.skipUnless(HAS_SKLEARN and HAS_SHAP, "Requires scikit-learn and shap")
    def test_treeshap_grouped_smoke(self):
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from src.explain import compute_treeshap_importance

        rng = np.random.default_rng(42)
        X = rng.normal(size=(40, 4))
        y = 2.0 * X[:, 0] + rng.normal(scale=0.1, size=40)
        rf = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=42).fit(X, y)
        cols = ["f0", "f1", "f2", "f3"]
        res = compute_treeshap_importance(rf, X[:10], cols, {"c0": ["f0", "f1"], "c1": ["f2", "f3"]}, {"fam": cols})
        self.assertIn("c0", res["corr_clusters"])
        self.assertIn("fam", res["semantic_families"])


if __name__ == "__main__":
    unittest.main()
