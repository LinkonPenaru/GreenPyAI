"""Leakage-ladder dataset splitting and AST deduplication for EnCoDe Track A.

Pure Python standard-library implementation so it runs identically in local
environments without third-party packages and on Kaggle/Colab.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
DEFAULT_TEST_FRACTION: float = 0.15
DEFAULT_N_SPLITS: int = 5
DEFAULT_MIN_ALPHA_NODES: int = 15

SPLIT_REGIMES: tuple[str, ...] = (
    "random",
    "vector_grouped",
    "program_grouped",
    "strict_grouped",
)

# 32 active EnCoDe base features (excluding constant `feature_classes_count`).
BASE_32_FEATURE_COLUMNS: tuple[str, ...] = (
    "feature_total_nodes",
    "feature_unique_node_types",
    "feature_max_depth",
    "feature_avg_depth",
    "feature_depth_variance",
    "feature_cyclomatic_complexity",
    "feature_cognitive_complexity",
    "feature_nesting_complexity",
    "feature_control_flow_complexity",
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
    "feature_avg_branching_factor",
    "feature_max_branching_factor",
    "feature_leaves_to_nodes_ratio",
    "feature_loops_count",
    "feature_conditionals_count",
    "feature_functions_count",
    "feature_try_blocks_count",
    "feature_vocabulary_size",
    "feature_program_length",
    "feature_program_volume",
    "feature_program_difficulty",
    "feature_program_effort",
)


def exact_ast_hash(node: ast.AST) -> str:
    """Return SHA-256 hash of exact AST structure without line/column attributes."""
    dumped = ast.dump(node, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def normalize_ast_hash(node: ast.AST) -> str:
    """Return SHA-256 hash of alpha-renamed AST with anonymized identifiers/literals.

    Variable, argument, function/class, and attribute identifiers are mapped
    deterministically in traversal order (preserving alpha-equivalence), and
    literal constants are replaced with their type tag while preserving full
    AST structure.
    """
    id_map: dict[str, str] = {}
    attr_map: dict[str, str] = {}

    def _get_id(name: str) -> str:
        if name not in id_map:
            id_map[name] = f"v{len(id_map)}"
        return id_map[name]

    def _get_attr(name: str) -> str:
        if name not in attr_map:
            attr_map[name] = f"a{len(attr_map)}"
        return attr_map[name]

    def _serialize(item: Any) -> str:
        if isinstance(item, ast.AST):
            cls_name = type(item).__name__
            if isinstance(item, ast.Constant):
                return f"Constant({type(item.value).__name__})"

            parts: list[str] = []
            for field in item._fields:
                val = getattr(item, field)
                if isinstance(item, ast.Name) and field == "id":
                    parts.append(f"id={_get_id(val)}")
                elif isinstance(item, ast.arg) and field == "arg":
                    parts.append(f"arg={_get_id(val)}")
                elif (
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and field == "name"
                ):
                    parts.append(f"name={_get_id(val)}")
                elif isinstance(item, ast.Attribute) and field == "attr":
                    parts.append(f"attr={_get_attr(val)}")
                elif isinstance(item, ast.ExceptHandler) and field == "name" and val is not None:
                    parts.append(f"name={_get_id(val)}")
                elif isinstance(item, (ast.Global, ast.Nonlocal)) and field == "names":
                    renamed = ",".join(_get_id(n) for n in val)
                    parts.append(f"names=[{renamed}]")
                elif isinstance(item, ast.keyword) and field == "arg" and val is not None:
                    parts.append(f"arg={_get_attr(val)}")
                else:
                    parts.append(f"{field}={_serialize(val)}")
            return f"{cls_name}({', '.join(parts)})"
        if isinstance(item, list):
            return "[" + ", ".join(_serialize(elem) for elem in item) + "]"
        return repr(item)

    canonical = _serialize(node)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def count_ast_nodes(node: ast.AST) -> int:
    """Count total AST nodes in a subtree."""
    return sum(1 for _ in ast.walk(node))


def find_block_node(
    tree: ast.AST, block_type: str, start_line: int, end_line: int
) -> ast.AST | None:
    """Locate the AST node matching block_type and [start_line, end_line]."""
    for node in ast.walk(tree):
        if (
            type(node).__name__ == block_type
            and getattr(node, "lineno", None) == start_line
            and getattr(node, "end_lineno", None) == end_line
        ):
            return node
    return None


def load_dataset_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Load EnCoDe CSV rows using stdlib csv.DictReader."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def annotate_ast_hashes(
    rows: Sequence[dict[str, Any]],
    code_dir: str | Path,
) -> list[dict[str, Any]]:
    """Return a copy of rows annotated with exact_ast_hash, alpha_ast_hash, and ast_total_nodes."""
    code_root = Path(code_dir)
    parsed_trees: dict[str, ast.AST | None] = {}
    annotated: list[dict[str, Any]] = []

    for row in rows:
        out = dict(row)
        code_name = str(row["code_name"])
        if code_name not in parsed_trees:
            file_path = code_root / f"{code_name}.py"
            if not file_path.exists():
                parsed_trees[code_name] = None
            else:
                source = file_path.read_text(encoding="utf-8")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    try:
                        parsed_trees[code_name] = ast.parse(source)
                    except SyntaxError:
                        parsed_trees[code_name] = None

        tree = parsed_trees[code_name]
        node: ast.AST | None = None
        if tree is not None:
            node = find_block_node(
                tree,
                str(row["block_type"]),
                int(row["start_line"]),
                int(row["end_line"]),
            )

        if node is not None:
            out["exact_ast_hash"] = exact_ast_hash(node)
            out["alpha_ast_hash"] = normalize_ast_hash(node)
            out["ast_total_nodes"] = count_ast_nodes(node)
        else:
            out.setdefault("exact_ast_hash", "")
            out.setdefault("alpha_ast_hash", "")
            out.setdefault("ast_total_nodes", int(float(row.get("feature_total_nodes", 0) or 0)))

        annotated.append(out)

    return annotated


class UnionFind:
    """Disjoint-set data structure with path compression and union by size."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _row_total_nodes(row: dict[str, Any]) -> int:
    if "ast_total_nodes" in row and row["ast_total_nodes"] not in ("", None):
        return int(float(row["ast_total_nodes"]))
    if "feature_total_nodes" in row and row["feature_total_nodes"] not in ("", None):
        return int(float(row["feature_total_nodes"]))
    return 0


def build_strict_groups(
    rows: Sequence[dict[str, Any]],
    min_alpha_nodes: int = DEFAULT_MIN_ALPHA_NODES,
) -> list[str]:
    """Group rows via Union-Find on code_name, exact_ast_hash, and non-trivial alpha_ast_hash."""
    n = len(rows)
    uf = UnionFind(n)

    by_code_name: dict[str, int] = {}
    by_exact_hash: dict[str, int] = {}
    by_alpha_hash: dict[str, int] = {}

    for idx, row in enumerate(rows):
        code_name = str(row.get("code_name", "") or "")
        if code_name:
            if code_name in by_code_name:
                uf.union(idx, by_code_name[code_name])
            else:
                by_code_name[code_name] = idx

        exact_h = str(row.get("exact_ast_hash", "") or "")
        if exact_h:
            if exact_h in by_exact_hash:
                uf.union(idx, by_exact_hash[exact_h])
            else:
                by_exact_hash[exact_h] = idx

        alpha_h = str(row.get("alpha_ast_hash", "") or "")
        if alpha_h and _row_total_nodes(row) >= min_alpha_nodes:
            if alpha_h in by_alpha_hash:
                uf.union(idx, by_alpha_hash[alpha_h])
            else:
                by_alpha_hash[alpha_h] = idx

    return [f"strict_{uf.find(i)}" for i in range(n)]


def _vector_group_key(row: dict[str, Any]) -> str:
    vals = []
    for col in BASE_32_FEATURE_COLUMNS:
        raw = row.get(col, 0.0)
        vals.append(f"{float(raw):.12g}")
    return hashlib.sha256("|".join(vals).encode("utf-8")).hexdigest()


def get_regime_groups(
    rows: Sequence[dict[str, Any]],
    regime: str,
    min_alpha_nodes: int = DEFAULT_MIN_ALPHA_NODES,
) -> list[str]:
    """Compute per-row group identifiers for the requested leakage-ladder regime."""
    if regime == "random":
        return [f"row_{i}" for i in range(len(rows))]
    if regime == "vector_grouped":
        return [_vector_group_key(r) for r in rows]
    if regime == "program_grouped":
        return [str(r["code_name"]) for r in rows]
    if regime == "strict_grouped":
        return build_strict_groups(rows, min_alpha_nodes=min_alpha_nodes)
    raise ValueError(f"Unknown split regime: {regime!r}. Expected one of {SPLIT_REGIMES}.")


def make_grouped_split(
    groups: Sequence[str],
    seed: int,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    n_splits: int = DEFAULT_N_SPLITS,
    regime: str = "custom",
) -> dict[str, Any]:
    """Create deterministic grouped train/test-vault split + K-fold grouped CV."""
    n_rows = len(groups)
    if n_rows == 0:
        raise ValueError("Cannot split an empty dataset.")
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        group_to_indices[str(grp)].append(idx)

    unique_groups = sorted(group_to_indices.keys())
    if len(unique_groups) < n_splits + 1:
        raise ValueError(
            f"Need at least {n_splits + 1} groups for test vault + {n_splits}-fold CV, "
            f"got {len(unique_groups)}."
        )

    rng = random.Random(seed)
    shuffled_groups = list(unique_groups)
    rng.shuffle(shuffled_groups)

    target_test_size = max(1, round(n_rows * test_fraction))
    max_test_groups = len(shuffled_groups) - n_splits

    test_groups: list[str] = []
    test_count = 0
    for grp in shuffled_groups:
        if len(test_groups) >= max_test_groups:
            break
        grp_size = len(group_to_indices[grp])
        if test_count == 0 or test_count + grp_size <= target_test_size or (
            abs((test_count + grp_size) - target_test_size)
            < abs(test_count - target_test_size)
        ):
            test_groups.append(grp)
            test_count += grp_size
        if test_count >= target_test_size:
            break

    test_group_set = set(test_groups)
    pool_groups = [g for g in shuffled_groups if g not in test_group_set]

    # Sort pool groups by size descending (preserving shuffled tie-breaking) for balanced folds.
    pool_groups_sorted = sorted(
        pool_groups, key=lambda g: len(group_to_indices[g]), reverse=True
    )
    fold_bins: list[list[int]] = [[] for _ in range(n_splits)]
    for grp in pool_groups_sorted:
        smallest_fold = min(range(n_splits), key=lambda k: len(fold_bins[k]))
        fold_bins[smallest_fold].extend(group_to_indices[grp])

    test_indices = sorted(i for g in test_groups for i in group_to_indices[g])
    train_pool_indices = sorted(i for b in fold_bins for i in b)

    folds: list[dict[str, Any]] = []
    for k in range(n_splits):
        val_indices = sorted(fold_bins[k])
        val_set = set(val_indices)
        train_indices = [i for i in train_pool_indices if i not in val_set]
        folds.append(
            {
                "fold": k,
                "train_indices": train_indices,
                "val_indices": val_indices,
            }
        )

    return {
        "regime": regime,
        "seed": seed,
        "test_fraction": test_fraction,
        "n_splits": n_splits,
        "num_rows": n_rows,
        "num_groups": len(unique_groups),
        "test_indices": test_indices,
        "train_pool_indices": train_pool_indices,
        "folds": folds,
    }


def generate_all_splits(
    rows: Sequence[dict[str, Any]],
    seeds: Iterable[int] = DEFAULT_SEEDS,
    regimes: Iterable[str] = SPLIT_REGIMES,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    n_splits: int = DEFAULT_N_SPLITS,
    min_alpha_nodes: int = DEFAULT_MIN_ALPHA_NODES,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Generate deterministic splits for all requested regimes and seeds."""
    results: dict[str, dict[int, dict[str, Any]]] = {}
    seed_list = list(seeds)
    for regime in regimes:
        groups = get_regime_groups(rows, regime=regime, min_alpha_nodes=min_alpha_nodes)
        results[regime] = {
            seed: make_grouped_split(
                groups=groups,
                seed=seed,
                test_fraction=test_fraction,
                n_splits=n_splits,
                regime=regime,
            )
            for seed in seed_list
        }
    return results


def _collect_identifiers(
    rows: Sequence[dict[str, Any]],
    indices: Sequence[int],
    min_alpha_nodes: int,
) -> tuple[set[str], set[str], set[str]]:
    code_names: set[str] = set()
    exact_hashes: set[str] = set()
    nontrivial_alpha: set[str] = set()
    for idx in indices:
        row = rows[idx]
        cn = str(row.get("code_name", "") or "")
        if cn:
            code_names.add(cn)
        eh = str(row.get("exact_ast_hash", "") or "")
        if eh:
            exact_hashes.add(eh)
        ah = str(row.get("alpha_ast_hash", "") or "")
        if ah and _row_total_nodes(row) >= min_alpha_nodes:
            nontrivial_alpha.add(ah)
    return code_names, exact_hashes, nontrivial_alpha


def verify_zero_overlap(
    rows: Sequence[dict[str, Any]],
    split_dict: dict[str, Any],
    min_alpha_nodes: int = DEFAULT_MIN_ALPHA_NODES,
) -> bool:
    """Assert 0 shared code_name, exact_ast_hash, and non-trivial alpha_ast_hash across splits."""
    test_indices: list[int] = split_dict["test_indices"]
    test_codes, test_exact, test_alpha = _collect_identifiers(
        rows, test_indices, min_alpha_nodes
    )

    for fold_info in split_dict["folds"]:
        fold_id = fold_info["fold"]
        train_idx = fold_info["train_indices"]
        val_idx = fold_info["val_indices"]

        train_codes, train_exact, train_alpha = _collect_identifiers(
            rows, train_idx, min_alpha_nodes
        )
        val_codes, val_exact, val_alpha = _collect_identifiers(
            rows, val_idx, min_alpha_nodes
        )

        pairs = (
            ("train", "val", train_codes, val_codes, train_exact, val_exact, train_alpha, val_alpha),
            ("train", "test", train_codes, test_codes, train_exact, test_exact, train_alpha, test_alpha),
            ("val", "test", val_codes, test_codes, val_exact, test_exact, val_alpha, test_alpha),
        )
        for left_name, right_name, lc, rc, le, re_, la, ra in pairs:
            shared_codes = lc & rc
            assert not shared_codes, (
                f"Fold {fold_id}: {left_name}/{right_name} share {len(shared_codes)} code_name(s)"
            )
            shared_exact = le & re_
            assert not shared_exact, (
                f"Fold {fold_id}: {left_name}/{right_name} share {len(shared_exact)} exact_ast_hash(es)"
            )
            shared_alpha = la & ra
            assert not shared_alpha, (
                f"Fold {fold_id}: {left_name}/{right_name} share {len(shared_alpha)} non-trivial alpha_ast_hash(es)"
            )

    return True


def save_splits_json(splits: dict[str, Any], path: str | Path) -> None:
    """Serialize split dictionary to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)


def load_splits_json(path: str | Path) -> dict[str, Any]:
    """Load split dictionary from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
