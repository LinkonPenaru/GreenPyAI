"""Unit tests for src/features.py (compatible with unittest and pytest)."""

import csv
import os
import unittest
from pathlib import Path

from src.features import (
    BLOCK_TYPES,
    ENCODE_BASE_FEATURE_NAMES,
    SMELL_FEATURE_NAMES,
    encode_block_type,
    extract_block_features,
    extract_file_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ENCODE_CSV = REPO_ROOT / "EnCoDe" / "d1" / "encode_dataset.csv"
ENCODE_CODE_DIR = (
    REPO_ROOT / "EnCoDe" / "d1" / "alpaca_18k_dataset_extracted" / "code"
)


class TestBlockExtractionAgainstEnCoDe(unittest.TestCase):
    """Verify block extraction matches EnCoDe/d1/encode_dataset.csv."""

    def test_sample_blocks_match_csv(self) -> None:
        if not ENCODE_CSV.exists() or not ENCODE_CODE_DIR.exists():
            self.skipTest("EnCoDe dataset files not present")

        target_codes = {"code_00003", "code_00013", "code_00020", "code_00031", "code_00033", "code_00040"}
        matched_rows = []
        with open(ENCODE_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["code_name"] in target_codes:
                    matched_rows.append(row)

        self.assertGreaterEqual(len(matched_rows), 6)

        for row in matched_rows:
            code_file = ENCODE_CODE_DIR / f"{row['code_name']}.py"
            source_code = code_file.read_text(encoding="utf-8")
            block_type = row["block_type"]
            start_line = int(row["start_line"])
            end_line = int(row["end_line"])

            feats = extract_block_features(
                source_code, block_type, start_line, end_line
            )

            # 32 base features + 6 one-hot + 8 smell = 46 keys
            self.assertEqual(len(feats), 46)
            self.assertNotIn("feature_classes_count", feats)

            for fname in ENCODE_BASE_FEATURE_NAMES:
                expected = float(row[fname])
                actual = float(feats[fname])
                self.assertAlmostEqual(
                    actual,
                    expected,
                    places=6,
                    msg=f"Mismatch for {row['code_name']} {row['block_id']} {fname}",
                )

            for bt in BLOCK_TYPES:
                expected_oh = 1 if bt == block_type else 0
                self.assertEqual(feats[f"block_type_{bt}"], expected_oh)

    def test_encode_block_type_helper(self) -> None:
        oh = encode_block_type("While")
        self.assertEqual(oh["block_type_While"], 1)
        self.assertEqual(sum(oh.values()), 1)
        self.assertEqual(len(oh), len(BLOCK_TYPES))

        unknown = encode_block_type("Module")
        self.assertEqual(sum(unknown.values()), 0)

    def test_missing_block_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_block_features("x = 1\n", "FunctionDef", 1, 1)


class TestFileExtraction(unittest.TestCase):
    """Verify whole-file feature extraction for Track B reuse."""

    def test_extract_file_features_keys_and_values(self) -> None:
        code = (
            "import math\n"
            "def add(a, b):\n"
            "    return a + b\n"
        )
        feats = extract_file_features(code)
        self.assertEqual(
            len(feats),
            len(ENCODE_BASE_FEATURE_NAMES) + len(SMELL_FEATURE_NAMES),
        )
        for fname in ENCODE_BASE_FEATURE_NAMES:
            self.assertIn(fname, feats)
        for sname in SMELL_FEATURE_NAMES:
            self.assertIn(sname, feats)

        self.assertEqual(feats["feature_functions_count"], 1)
        self.assertGreater(feats["feature_total_nodes"], 5)
        self.assertEqual(feats["smell_heavy_import_count"], 0)

    def test_empty_file_and_syntax_error(self) -> None:
        feats = extract_file_features("")
        self.assertEqual(feats["feature_total_nodes"], 1)
        self.assertEqual(feats["smell_max_loop_nesting_depth"], 0)

        with self.assertRaises(SyntaxError):
            extract_file_features("def broken(:\n")


class TestEnergySmellFeatures(unittest.TestCase):
    """Targeted unit tests for all 8 Python energy-smell features."""

    def test_smell_max_loop_nesting_depth(self) -> None:
        no_loop = "x = 1 + 2\n"
        self.assertEqual(extract_file_features(no_loop)["smell_max_loop_nesting_depth"], 0)

        nested = (
            "for i in range(3):\n"
            "    while i > 0:\n"
            "        for j in range(2):\n"
            "            pass\n"
            "        i -= 1\n"
        )
        self.assertEqual(extract_file_features(nested)["smell_max_loop_nesting_depth"], 3)

    def test_smell_has_recursion(self) -> None:
        rec_fn = (
            "def fact(n):\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * fact(n - 1)\n"
        )
        self.assertEqual(extract_file_features(rec_fn)["smell_has_recursion"], 1)

        rec_method = (
            "class Solver:\n"
            "    def dfs(self, node):\n"
            "        return self.dfs(node)\n"
        )
        self.assertEqual(extract_file_features(rec_method)["smell_has_recursion"], 1)

        non_rec = (
            "def square(n):\n"
            "    return n * n\n"
        )
        self.assertEqual(extract_file_features(non_rec)["smell_has_recursion"], 0)

    def test_smell_heavy_import_count(self) -> None:
        code = (
            "import os, sys\n"
            "import numpy as np\n"
            "from pandas import DataFrame, Series\n"
            "import torch.nn as nn\n"
        )
        self.assertEqual(extract_file_features(code)["smell_heavy_import_count"], 3)

    def test_smell_list_membership_in_loop(self) -> None:
        code = (
            "allowed = [1, 2, 3]\n"
            "seen_set = {4, 5}\n"
            "for x in range(10):\n"
            "    if x in allowed:\n"
            "        pass\n"
            "    if x in [7, 8, 9]:\n"
            "        pass\n"
            "    if x in seen_set:\n"
            "        pass\n"
        )
        self.assertEqual(
            extract_file_features(code)["smell_list_membership_in_loop"], 2
        )

    def test_smell_set_or_dict_count(self) -> None:
        code = (
            "a = {1, 2, 3}\n"
            "b = {'k': 1}\n"
            "c = set()\n"
            "d = dict()\n"
            "e = {x for x in range(3)}\n"
            "f = {x: x for x in range(3)}\n"
        )
        self.assertEqual(extract_file_features(code)["smell_set_or_dict_count"], 6)

    def test_smell_comprehension_count(self) -> None:
        code = (
            "a = [x for x in range(3)]\n"
            "b = {x for x in range(3)}\n"
            "c = {x: x for x in range(3)}\n"
            "d = sum(x for x in range(3))\n"
        )
        self.assertEqual(extract_file_features(code)["smell_comprehension_count"], 4)

    def test_smell_builtin_agg_count(self) -> None:
        code = (
            "vals = [1, 2, 3]\n"
            "r = sum(vals) + min(vals) + max(vals)\n"
            "ok = any(vals) and all(vals)\n"
            "n = len(vals)\n"
        )
        self.assertEqual(extract_file_features(code)["smell_builtin_agg_count"], 5)

    def test_smell_string_concat_in_loop(self) -> None:
        code = (
            "s = ''\n"
            "total = 0\n"
            "for ch in 'abc':\n"
            "    s += ch\n"
            "    s = s + '!'\n"
            "    total += 1\n"
        )
        self.assertEqual(
            extract_file_features(code)["smell_string_concat_in_loop"], 2
        )


if __name__ == "__main__":
    unittest.main()
