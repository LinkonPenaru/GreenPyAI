"""
Transparent baseline regressors for Track A (EnCoDe).

Includes:
- MedianBaselineRegressor: predicts the training-fold median target.
- SingleFeatureRuleRegressor: fits a simple 1D linear rule on a single static
  feature (e.g. code_lines, feature_loops_count, feature_total_nodes).
"""

from __future__ import annotations

import statistics
from typing import Iterable, Optional, Sequence


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals)


class MedianBaselineRegressor:
    """Predicts the constant median of training targets."""

    def __init__(self) -> None:
        self.median_: float = 0.0

    def fit(self, X, y: Iterable[float]) -> "MedianBaselineRegressor":
        y_list = [float(v) for v in y]
        if not y_list:
            raise ValueError("Cannot fit MedianBaselineRegressor on empty y.")
        self.median_ = float(statistics.median(y_list))
        return self

    def predict(self, X) -> list[float]:
        n = len(X)
        return [self.median_] * n


class SingleFeatureRuleRegressor:
    """
    Fits a transparent 1D linear rule y = slope * x_col + intercept
    using only a single named or indexed feature.
    """

    def __init__(self, feature_index: int = 0, feature_name: Optional[str] = None) -> None:
        self.feature_index = feature_index
        self.feature_name = feature_name
        self.slope_: float = 0.0
        self.intercept_: float = 0.0

    def _extract_col(self, X) -> list[float]:
        # Support pandas DataFrame, numpy ndarray, or list of dicts/sequences
        if hasattr(X, "iloc") and hasattr(X, "columns"):
            if self.feature_name is not None and self.feature_name in X.columns:
                return [float(v) for v in X[self.feature_name].tolist()]
            return [float(v) for v in X.iloc[:, self.feature_index].tolist()]
        if hasattr(X, "shape") and len(X.shape) == 2:
            return [float(v) for v in X[:, self.feature_index].tolist()]
        rows = list(X)
        if not rows:
            return []
        if isinstance(rows[0], dict):
            if self.feature_name is None:
                raise ValueError("feature_name is required when X is a sequence of dicts.")
            return [float(r[self.feature_name]) for r in rows]
        return [float(r[self.feature_index]) for r in rows]

    def fit(self, X, y: Iterable[float]) -> "SingleFeatureRuleRegressor":
        x_vals = self._extract_col(X)
        y_vals = [float(v) for v in y]
        if len(x_vals) != len(y_vals) or not x_vals:
            raise ValueError("X and y must be non-empty and have the same length.")

        mx = _mean(x_vals)
        my = _mean(y_vals)
        denom = sum((xi - mx) ** 2 for xi in x_vals)
        if denom == 0.0:
            self.slope_ = 0.0
            self.intercept_ = my
        else:
            numer = sum((xi - mx) * (yi - my) for xi, yi in zip(x_vals, y_vals))
            self.slope_ = numer / denom
            self.intercept_ = my - self.slope_ * mx
        return self

    def predict(self, X) -> list[float]:
        x_vals = self._extract_col(X)
        return [self.slope_ * xi + self.intercept_ for xi in x_vals]
