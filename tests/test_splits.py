"""Unit tests for src/splits.py (AST hashing, Union-Find, and leakage-ladder splits)."""

import ast
import tempfile
import unittest
from pathlib import Path

from src.splits import (
    BASE_32_FEATURE_COLUMNS,
    DEFAULT_SEEDS,
    SPLIT_REGIMES,
    UnionFind,
    annotate_ast_hashes,
    build_strict_groups,
    exact_ast_hash,
    generate_all_splits,
    get_regime_groups,
    load_dataset_rows,
    load_splits_json,
    normalize_ast_hash,
    save_splits_json,
    verify_zero_overlap,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CSV = REPO_ROOT / "EnCoDe" / "d1" / "encode_dataset.csv"
CODE_DIR = REPO_ROOT / "EnCoDe" / "d1" / "alpaca_18k_dataset_extracted" / "code"


class TestAstHashing(unittest.TestCase):
    def test_exact_ast_hash_ignores_lines_and_whitespace(self) -> None:
        src_a = "def foo(x):\n    return x + 1\n"
        src_b = "\n\n\ndef foo(x):\n    return   x   +   1\n"
        src_c = "def bar(x):\n    return x + 1\n"

        node_a = ast.parse(src_a).body[0]
        node_b = ast.parse(src_b).body[0]
        node_c = ast.parse(src_c).body[0]

        self.assertEqual(exact_ast_hash(node_a), exact_ast_hash(node_b))
        self.assertNotEqual(exact_ast_hash(node_a), exact_ast_hash(node_c))

    def test_normalize_ast_hash_alpha_equivalence(self) -> None:
        src_a = (
            "def compute_sum(items, obj):\n"
            "    total = 0\n"
            "    for x in items:\n"
            "        total += x + obj.val\n"
            "    return total\n"
        )
        src_b = (
            "def accumulate(arr, helper):\n"
            "    acc = 42\n"
            "    for elem in arr:\n"
            "        acc += elem + helper.weight\n"
            "    return acc\n"
        )
        src_diff = (
            "def accumulate(arr, helper):\n"
            "    acc = 42\n"
            "    for elem in arr:\n"
            "        acc += acc + helper.weight\n"
            "    return acc\n"
        )

        node_a = ast.parse(src_a).body[0]
        node_b = ast.parse(src_b).body[0]
        node_diff = ast.parse(src_diff).body[0]

        self.assertEqual(normalize_ast_hash(node_a), normalize_ast_hash(node_b))
        self.assertNotEqual(normalize_ast_hash(node_a), normalize_ast_hash(node_diff))
        # Ensure AST node was not mutated
        self.assertEqual(node_a.name, "compute_sum")


class TestUnionFindGrouping(unittest.TestCase):
    def test_union_find_merges_and_respects_alpha_threshold(self) -> None:
        rows = [
            {"code_name": "p1", "exact_ast_hash": "e1", "alpha_ast_hash": "a_triv", "ast_total_nodes": 8},
            {"code_name": "p2", "exact_ast_hash": "e2", "alpha_ast_hash": "a_triv", "ast_total_nodes": 8},
            {"code_name": "p3", "exact_ast_hash": "e3", "alpha_ast_hash": "a_big", "ast_total_nodes": 20},
            {"code_name": "p4", "exact_ast_hash": "e4", "alpha_ast_hash": "a_big", "ast_total_nodes": 20},
            {"code_name": "p4", "exact_ast_hash": "e5", "alpha_ast_hash": "a_other", "ast_total_nodes": 10},
            {"code_name": "p5", "exact_ast_hash": "e5", "alpha_ast_hash": "a_other2", "ast_total_nodes": 10},
        ]
        groups = build_strict_groups(rows, min_alpha_nodes=15)

        # Trivial alpha hash (< 15 nodes) must NOT merge p1 and p2
        self.assertNotEqual(groups[0], groups[1])
        # Non-trivial alpha hash (>= 15 nodes) MUST merge row 2 and row 3
        self.assertEqual(groups[2], groups[3])
        # Transitive merge via code_name (p4) and exact_ast_hash (e5)
        self.assertEqual(groups[3], groups[4])
        self.assertEqual(groups[4], groups[5])

    def test_union_find_class(self) -> None:
        uf = UnionFind(4)
        uf.union(0, 1)
        uf.union(2, 3)
        self.assertNotEqual(uf.find(0), uf.find(2))
        uf.union(1, 2)
        self.assertEqual(uf.find(0), uf.find(3))


class TestEnCoDeLeakageLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw_rows = load_dataset_rows(DATASET_CSV)
        cls.rows = annotate_ast_hashes(raw_rows, CODE_DIR)
        cls.all_splits = generate_all_splits(
            cls.rows,
            seeds=DEFAULT_SEEDS,
            regimes=SPLIT_REGIMES,
            test_fraction=0.15,
            n_splits=5,
            min_alpha_nodes=15,
        )

    def test_dataset_ast_annotation_complete(self) -> None:
        self.assertEqual(len(self.rows), 8358)
        missing_exact = sum(1 for r in self.rows if not r["exact_ast_hash"])
        missing_alpha = sum(1 for r in self.rows if not r["alpha_ast_hash"])
        self.assertEqual(missing_exact, 0)
        self.assertEqual(missing_alpha, 0)

    def test_all_regimes_and_seeds_partition_cleanly(self) -> None:
        n_rows = len(self.rows)
        expected_all = set(range(n_rows))

        for regime in SPLIT_REGIMES:
            self.assertIn(regime, self.all_splits)
            for seed in DEFAULT_SEEDS:
                split_dict = self.all_splits[regime][seed]
                test_idx = split_dict["test_indices"]
                pool_idx = split_dict["train_pool_indices"]

                self.assertEqual(len(set(test_idx)), len(test_idx))
                self.assertEqual(len(set(pool_idx)), len(pool_idx))
                self.assertEqual(set(test_idx) & set(pool_idx), set())
                self.assertEqual(set(test_idx) | set(pool_idx), expected_all)

                test_frac = len(test_idx) / n_rows
                self.assertGreater(test_frac, 0.12)
                self.assertLess(test_frac, 0.18)

                self.assertEqual(len(split_dict["folds"]), 5)
                val_union = set()
                for fold in split_dict["folds"]:
                    tr = set(fold["train_indices"])
                    va = set(fold["val_indices"])
                    self.assertEqual(tr & va, set())
                    self.assertEqual(tr | va, set(pool_idx))
                    self.assertEqual(va & val_union, set())
                    val_union |= va
                self.assertEqual(val_union, set(pool_idx))

    def test_determinism_across_runs(self) -> None:
        again = generate_all_splits(
            self.rows,
            seeds=[42],
            regimes=["strict_grouped"],
            test_fraction=0.15,
            n_splits=5,
        )
        self.assertEqual(
            self.all_splits["strict_grouped"][42],
            again["strict_grouped"][42],
        )
        self.assertNotEqual(
            self.all_splits["strict_grouped"][42]["test_indices"],
            self.all_splits["strict_grouped"][101]["test_indices"],
        )

    def test_vector_grouped_zero_shared_vectors(self) -> None:
        def _vec(r: dict) -> tuple:
            return tuple(f"{float(r[c]):.12g}" for c in BASE_32_FEATURE_COLUMNS)

        split_dict = self.all_splits["vector_grouped"][42]
        test_vecs = {_vec(self.rows[i]) for i in split_dict["test_indices"]}
        for fold in split_dict["folds"]:
            tr_vecs = {_vec(self.rows[i]) for i in fold["train_indices"]}
            va_vecs = {_vec(self.rows[i]) for i in fold["val_indices"]}
            self.assertEqual(tr_vecs & va_vecs, set())
            self.assertEqual(tr_vecs & test_vecs, set())
            self.assertEqual(va_vecs & test_vecs, set())

    def test_program_grouped_zero_shared_code_name(self) -> None:
        split_dict = self.all_splits["program_grouped"][42]
        test_codes = {self.rows[i]["code_name"] for i in split_dict["test_indices"]}
        for fold in split_dict["folds"]:
            tr_codes = {self.rows[i]["code_name"] for i in fold["train_indices"]}
            va_codes = {self.rows[i]["code_name"] for i in fold["val_indices"]}
            self.assertEqual(tr_codes & va_codes, set())
            self.assertEqual(tr_codes & test_codes, set())
            self.assertEqual(va_codes & test_codes, set())

    def test_strict_grouped_verify_zero_overlap_all_seeds(self) -> None:
        for seed in DEFAULT_SEEDS:
            split_dict = self.all_splits["strict_grouped"][seed]
            self.assertTrue(verify_zero_overlap(self.rows, split_dict, min_alpha_nodes=15))

    def test_verify_zero_overlap_catches_leakage(self) -> None:
        # Random split on EnCoDe must fail strict zero-overlap verification
        random_split = self.all_splits["random"][42]
        with self.assertRaises(AssertionError):
            verify_zero_overlap(self.rows, random_split, min_alpha_nodes=15)

    def test_json_roundtrip(self) -> None:
        subset = {"strict_grouped": {"42": self.all_splits["strict_grouped"][42]}}
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "splits.json"
            save_splits_json(subset, out_file)
            loaded = load_splits_json(out_file)
            self.assertEqual(subset, loaded)

    def test_invalid_regime_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_regime_groups(self.rows[:10], regime="nonexistent")


if __name__ == "__main__":
    unittest.main()
