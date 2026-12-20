"""Static AST feature extraction for Python code blocks and files.

Extracts the 32 active EnCoDe base AST/Halstead/complexity features (excluding
the constant ``feature_classes_count``), one-hot ``block_type`` encodings, and
8 Python energy-smell features using only the Python 3 standard library (with an
optional ``radon`` import if available). Zero code execution is performed.
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:  # Optional dependency on Kaggle; stdlib AST extractor is always primary.
    import radon.complexity as _radon_complexity  # type: ignore
except ImportError:  # pragma: no cover - expected locally without pip packages
    _radon_complexity = None


BLOCK_TYPES: Tuple[str, ...] = (
    "FunctionDef",
    "For",
    "While",
    "If",
    "Try",
    "With",
)

ENCODE_BASE_FEATURE_NAMES: Tuple[str, ...] = (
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

SMELL_FEATURE_NAMES: Tuple[str, ...] = (
    "smell_max_loop_nesting_depth",
    "smell_has_recursion",
    "smell_heavy_import_count",
    "smell_list_membership_in_loop",
    "smell_set_or_dict_count",
    "smell_comprehension_count",
    "smell_builtin_agg_count",
    "smell_string_concat_in_loop",
)

HEAVY_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "numpy",
        "np",
        "pandas",
        "pd",
        "scipy",
        "torch",
        "tensorflow",
        "tf",
        "keras",
        "sklearn",
        "cv2",
        "PIL",
        "matplotlib",
        "seaborn",
        "numba",
        "jax",
        "dask",
        "pyspark",
        "polars",
        "transformers",
        "xgboost",
        "lightgbm",
        "catboost",
        "statsmodels",
        "sympy",
        "nltk",
        "spacy",
        "sqlalchemy",
        "requests",
        "urllib3",
        "aiohttp",
    }
)

BUILTIN_AGG_FUNCTIONS: frozenset[str] = frozenset(
    {"sum", "any", "all", "min", "max"}
)

SET_OR_DICT_CONSTRUCTORS: frozenset[str] = frozenset(
    {"set", "dict", "frozenset", "defaultdict", "Counter", "OrderedDict"}
)

_LOOP_NODE_TYPES = (ast.For, ast.AsyncFor, ast.While)
_COMP_NODE_TYPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_WHITESPACE_RE = re.compile(r"\s+")


def encode_block_type(block_type: str) -> Dict[str, int]:
    """Return a one-hot encoding dict for the 6 EnCoDe block types."""
    return {
        f"block_type_{bt}": 1 if block_type == bt else 0
        for bt in BLOCK_TYPES
    }


def _shannon_entropy(counter: Counter) -> float:
    """Compute Shannon entropy (base 2) over counts."""
    if not counter:
        return 0.0
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


class _EnCoDeASTVisitor(ast.NodeVisitor):
    """AST visitor replicating EnCoDe/d1/feature_extraction.py metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.node_counts: Counter = Counter()
        self.node_depths: List[int] = []
        self.variable_names: List[str] = []
        self.function_calls: List[str] = []
        self.attribute_accesses: List[str] = []
        self.literal_values: List[str] = []
        self.operator_sequences: List[str] = []
        self.control_flow_paths: List[str] = []
        self.loop_nesting_depths: List[int] = []
        self.conditional_nesting_depths: List[int] = []
        self.leaf_nodes: int = 0
        self.branching_factors: List[int] = []

        self.current_depth: int = 0
        self.max_depth_seen: int = 0
        self.control_flow_stack: List[str] = []
        self.loop_depth: int = 0
        self.conditional_depth: int = 0

        self.cyclomatic_complexity: int = 1
        self.cognitive_complexity: int = 0

        self.operators: Set[str] = set()
        self.operands: Set[str] = set()
        self.total_operators: int = 0
        self.total_operands: int = 0

    def extract(self, node: ast.AST) -> Dict[str, float]:
        self.reset()
        self.visit(node)
        return self._compute_features()

    def generic_visit(self, node: ast.AST) -> None:
        node_type = type(node).__name__
        self.node_counts[node_type] += 1
        self.node_depths.append(self.current_depth)
        self.max_depth_seen = max(self.max_depth_seen, self.current_depth)

        children = list(ast.iter_child_nodes(node))
        self.branching_factors.append(len(children))
        if not children:
            self.leaf_nodes += 1

        self.current_depth += 1
        super().generic_visit(node)
        self.current_depth -= 1

    def visit_Name(self, node: ast.Name) -> None:
        self.variable_names.append(node.id)
        self.operands.add(node.id)
        self.total_operands += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            self.function_calls.append(node.func.id)
        elif isinstance(node.func, ast.Attribute) and hasattr(node.func, "attr"):
            self.function_calls.append(f"method:{node.func.attr}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if hasattr(node, "attr"):
            self.attribute_accesses.append(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        val = str(node.value)
        self.literal_values.append(val)
        self.operands.add(val)
        self.total_operands += 1
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_name = type(node.op).__name__
        self.operator_sequences.append(op_name)
        self.operators.add(op_name)
        self.total_operators += 1
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for op in node.ops:
            op_name = type(op).__name__
            self.operator_sequences.append(op_name)
            self.operators.add(op_name)
            self.total_operators += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        op_name = type(node.op).__name__
        self.operator_sequences.append(op_name)
        self.operators.add(op_name)
        self.total_operators += 1
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self.cyclomatic_complexity += 1
        self.cognitive_complexity += 1 + self.conditional_depth
        self.conditional_depth += 1
        self.conditional_nesting_depths.append(self.conditional_depth)
        self.control_flow_stack.append("If")
        self.control_flow_paths.append("->".join(self.control_flow_stack))
        self.generic_visit(node)
        self.conditional_depth -= 1
        self.control_flow_stack.pop()

    def _visit_loop(self, node: ast.AST, label: str) -> None:
        self.cyclomatic_complexity += 1
        self.cognitive_complexity += 1 + self.loop_depth
        self.loop_depth += 1
        self.loop_nesting_depths.append(self.loop_depth)
        self.control_flow_stack.append(label)
        self.control_flow_paths.append("->".join(self.control_flow_stack))
        self.generic_visit(node)
        self.loop_depth -= 1
        self.control_flow_stack.pop()

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop(node, "For")

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop(node, "While")

    def visit_Try(self, node: ast.Try) -> None:
        self.cyclomatic_complexity += 1
        self.cognitive_complexity += 1
        self.control_flow_stack.append("Try")
        self.control_flow_paths.append("->".join(self.control_flow_stack))
        self.generic_visit(node)
        self.control_flow_stack.pop()

    def _compute_features(self) -> Dict[str, float]:
        total_nodes = len(self.node_depths)
        denom = max(1, total_nodes)

        avg_depth = statistics.mean(self.node_depths) if self.node_depths else 0.0
        depth_variance = (
            statistics.variance(self.node_depths)
            if len(self.node_depths) > 1
            else 0.0
        )

        max_loop_nesting = (
            max(self.loop_nesting_depths) if self.loop_nesting_depths else 0
        )
        max_cond_nesting = (
            max(self.conditional_nesting_depths)
            if self.conditional_nesting_depths
            else 0
        )

        n1 = len(self.operators)
        n2 = len(self.operands)
        N1 = self.total_operators
        N2 = self.total_operands
        vocabulary_size = n1 + n2
        program_length = N1 + N2
        program_volume = program_length * (
            math.log2(vocabulary_size) if vocabulary_size > 0 else 0.0
        )
        program_difficulty = (n1 * N2) / (2 * n2) if n2 > 0 else 0.0
        program_effort = program_difficulty * program_volume

        return {
            "feature_total_nodes": total_nodes,
            "feature_unique_node_types": len(self.node_counts),
            "feature_max_depth": self.max_depth_seen,
            "feature_avg_depth": avg_depth,
            "feature_depth_variance": depth_variance,
            "feature_cyclomatic_complexity": self.cyclomatic_complexity,
            "feature_cognitive_complexity": self.cognitive_complexity,
            "feature_nesting_complexity": max_loop_nesting + max_cond_nesting,
            "feature_control_flow_complexity": len(set(self.control_flow_paths)),
            "feature_operator_density": len(self.operator_sequences) / denom,
            "feature_literal_density": len(self.literal_values) / denom,
            "feature_call_density": len(self.function_calls) / denom,
            "feature_variable_density": len(self.variable_names) / denom,
            "feature_attribute_density": len(self.attribute_accesses) / denom,
            "feature_node_type_entropy": _shannon_entropy(self.node_counts),
            "feature_operator_entropy": _shannon_entropy(
                Counter(self.operator_sequences)
            ),
            "feature_variable_entropy": _shannon_entropy(
                Counter(self.variable_names)
            ),
            "feature_unique_variables": len(set(self.variable_names)),
            "feature_unique_operators": len(set(self.operator_sequences)),
            "feature_unique_functions": len(set(self.function_calls)),
            "feature_avg_branching_factor": (
                statistics.mean(self.branching_factors)
                if self.branching_factors
                else 0.0
            ),
            "feature_max_branching_factor": (
                max(self.branching_factors) if self.branching_factors else 0
            ),
            "feature_leaves_to_nodes_ratio": self.leaf_nodes / denom,
            "feature_loops_count": (
                self.node_counts.get("For", 0)
                + self.node_counts.get("While", 0)
            ),
            "feature_conditionals_count": self.node_counts.get("If", 0),
            "feature_functions_count": self.node_counts.get("FunctionDef", 0),
            "feature_try_blocks_count": self.node_counts.get("Try", 0),
            "feature_vocabulary_size": vocabulary_size,
            "feature_program_length": program_length,
            "feature_program_volume": program_volume,
            "feature_program_difficulty": program_difficulty,
            "feature_program_effort": program_effort,
        }


def _collect_var_types(tree: ast.AST) -> Tuple[Set[str], Set[str]]:
    """Collect variable names statically inferred as lists or strings."""
    list_vars: Set[str] = set()
    str_vars: Set[str] = set()

    def _is_list_expr(expr: Optional[ast.AST]) -> bool:
        if expr is None:
            return False
        if isinstance(expr, (ast.List, ast.ListComp)):
            return True
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            return expr.func.id == "list"
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            return _is_list_expr(expr.left) or _is_list_expr(expr.right)
        return False

    def _is_str_expr(expr: Optional[ast.AST]) -> bool:
        if expr is None:
            return False
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return True
        if isinstance(expr, ast.JoinedStr):
            return True
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            return expr.func.id == "str"
        return False

    def _annotation_name(ann: Optional[ast.AST]) -> Optional[str]:
        if isinstance(ann, ast.Name):
            return ann.id
        if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
            return ann.value.id
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if _is_list_expr(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        list_vars.add(tgt.id)
            if _is_str_expr(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        str_vars.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            ann_name = _annotation_name(node.annotation)
            if ann_name in ("list", "List") or _is_list_expr(node.value):
                list_vars.add(node.target.id)
            if ann_name == "str" or _is_str_expr(node.value):
                str_vars.add(node.target.id)
        elif isinstance(node, ast.arg) and node.annotation is not None:
            ann_name = _annotation_name(node.annotation)
            if ann_name in ("list", "List"):
                list_vars.add(node.arg)
            elif ann_name == "str":
                str_vars.add(node.arg)

    return list_vars, str_vars


class _EnergySmellVisitor(ast.NodeVisitor):
    """Static AST visitor for the 8 Python energy-smell features."""

    def __init__(
        self,
        known_list_vars: Optional[Set[str]] = None,
        known_str_vars: Optional[Set[str]] = None,
    ) -> None:
        self.known_list_vars: Set[str] = set(known_list_vars or ())
        self.known_str_vars: Set[str] = set(known_str_vars or ())

        self.loop_depth: int = 0
        self.max_loop_nesting_depth: int = 0
        self.has_recursion: int = 0
        self.heavy_import_count: int = 0
        self.list_membership_in_loop: int = 0
        self.set_or_dict_count: int = 0
        self.comprehension_count: int = 0
        self.builtin_agg_count: int = 0
        self.string_concat_in_loop: int = 0

        self._func_stack: List[str] = []

    def extract(self, node: ast.AST) -> Dict[str, int]:
        self.visit(node)
        return {
            "smell_max_loop_nesting_depth": self.max_loop_nesting_depth,
            "smell_has_recursion": self.has_recursion,
            "smell_heavy_import_count": self.heavy_import_count,
            "smell_list_membership_in_loop": self.list_membership_in_loop,
            "smell_set_or_dict_count": self.set_or_dict_count,
            "smell_comprehension_count": self.comprehension_count,
            "smell_builtin_agg_count": self.builtin_agg_count,
            "smell_string_concat_in_loop": self.string_concat_in_loop,
        }

    def _is_list_operand(self, expr: ast.AST) -> bool:
        if isinstance(expr, (ast.List, ast.ListComp)):
            return True
        if isinstance(expr, ast.Name) and expr.id in self.known_list_vars:
            return True
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            return expr.func.id == "list"
        return False

    def _is_str_expr(self, expr: ast.AST) -> bool:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return True
        if isinstance(expr, ast.JoinedStr):
            return True
        if isinstance(expr, ast.Name) and expr.id in self.known_str_vars:
            return True
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            return expr.func.id == "str"
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return self._is_str_expr(expr.left) or self._is_str_expr(expr.right)
        return False

    def _visit_func(self, node: ast.AST, name: str) -> None:
        self._func_stack.append(name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node, node.name)

    def _visit_loop(self, node: ast.AST) -> None:
        self.loop_depth += 1
        if self.loop_depth > self.max_loop_nesting_depth:
            self.max_loop_nesting_depth = self.loop_depth
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in HEAVY_IMPORT_MODULES:
                self.heavy_import_count += 1
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root = node.module.split(".")[0]
            if root in HEAVY_IMPORT_MODULES:
                self.heavy_import_count += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in self._func_stack:
                self.has_recursion = 1
            if fname in BUILTIN_AGG_FUNCTIONS:
                self.builtin_agg_count += 1
            if fname in SET_OR_DICT_CONSTRUCTORS:
                self.set_or_dict_count += 1
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in self._func_stack:
                self.has_recursion = 1
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if self.loop_depth > 0:
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and self._is_list_operand(
                    comp
                ):
                    self.list_membership_in_loop += 1
        self.generic_visit(node)

    def visit_Set(self, node: ast.Set) -> None:
        self.set_or_dict_count += 1
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        self.set_or_dict_count += 1
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self.comprehension_count += 1
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.comprehension_count += 1
        self.set_or_dict_count += 1
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.comprehension_count += 1
        self.set_or_dict_count += 1
        self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self.comprehension_count += 1
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self.loop_depth > 0 and isinstance(node.op, ast.Add):
            target_is_str = (
                isinstance(node.target, ast.Name)
                and node.target.id in self.known_str_vars
            )
            if target_is_str or self._is_str_expr(node.value):
                self.string_concat_in_loop += 1
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            self.loop_depth > 0
            and isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Add)
        ):
            target_is_str = any(
                isinstance(t, ast.Name) and t.id in self.known_str_vars
                for t in node.targets
            )
            if target_is_str or self._is_str_expr(node.value):
                self.string_concat_in_loop += 1
        self.generic_visit(node)


def _find_block_node(
    tree: ast.AST, block_type: str, start_line: int, end_line: int
) -> ast.AST:
    """Locate the AST node matching (block_type, start_line, end_line)."""
    line_matches: List[ast.AST] = []
    for node in ast.walk(tree):
        if type(node).__name__ != block_type:
            continue
        if getattr(node, "lineno", None) != start_line:
            continue
        if getattr(node, "end_lineno", None) == end_line:
            return node
        line_matches.append(node)

    if line_matches:
        return line_matches[0]
    raise ValueError(
        f"Block {block_type} at lines {start_line}-{end_line} not found in source."
    )


def extract_block_features(
    source_code: str,
    block_type: str,
    start_line: int,
    end_line: int,
) -> Dict[str, Any]:
    """Extract EnCoDe base, one-hot block_type, and energy-smell features for a block.

    Args:
        source_code: Full Python source string containing the block.
        block_type: AST node class name (e.g. ``FunctionDef``, ``For``, ``If``).
        start_line: 1-based start line of the block in ``source_code``.
        end_line: 1-based end line of the block in ``source_code``.

    Returns:
        Flat dictionary with 32 ``feature_*`` keys, 6 ``block_type_*`` one-hot
        keys, and 8 ``smell_*`` keys.
    """
    tree = ast.parse(source_code)
    node = _find_block_node(tree, block_type, start_line, end_line)

    base_features = _EnCoDeASTVisitor().extract(node)
    list_vars, str_vars = _collect_var_types(tree)
    smell_features = _EnergySmellVisitor(list_vars, str_vars).extract(node)
    block_one_hot = encode_block_type(block_type)

    result: Dict[str, Any] = {}
    result.update(base_features)
    result.update(block_one_hot)
    result.update(smell_features)
    return result


def extract_file_features(source_code: str) -> Dict[str, Any]:
    """Extract EnCoDe base and energy-smell features for a whole Python file.

    Args:
        source_code: Full Python source string of the file.

    Returns:
        Flat dictionary with 32 ``feature_*`` keys and 8 ``smell_*`` keys.
    """
    tree = ast.parse(source_code)
    base_features = _EnCoDeASTVisitor().extract(tree)
    list_vars, str_vars = _collect_var_types(tree)
    smell_features = _EnergySmellVisitor(list_vars, str_vars).extract(tree)

    result: Dict[str, Any] = {}
    result.update(base_features)
    result.update(smell_features)
    return result


def get_radon_cyclomatic_complexity(source_code: str) -> Optional[int]:
    """Optional radon cyclomatic complexity sum, or None if radon is absent."""
    if _radon_complexity is None:
        return None
    blocks = _radon_complexity.cc_visit(source_code)
    return sum(b.complexity for b in blocks) if blocks else 1
