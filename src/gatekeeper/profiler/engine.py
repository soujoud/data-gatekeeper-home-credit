"""Profiling engine for Module 1.

Builds ``profiling_report.json``: missing values, cardinality, per-column
statistics and distributions, type-consistency issues, the strongest
correlations and the rule-engine findings. The result is a plain,
JSON-serialisable dict and is deterministic (no timestamps). The input DataFrame
is never modified.

Optional keys read from the ``profiler`` section of ``config/pipeline.yaml``:
``missing_threshold_warning`` (0.40), ``correlation_method`` ("pearson"),
``top_correlation_pairs`` (10) and ``histogram_bins`` (10).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from gatekeeper.profiler.metadata import infer_column_types
from gatekeeper.profiler.rules import detect_findings
from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)

REPORT_VERSION = "1.0"
DEFAULT_MISSING_THRESHOLD = 0.40
DEFAULT_CORRELATION_METHOD = "pearson"
DEFAULT_TOP_PAIRS = 10
DEFAULT_BINS = 10
TOP_VALUES = 5
LOW_CARDINALITY_MAX = 20
HIGH_CARDINALITY_RATIO = 0.5
MIN_CORRELATION_COLUMNS = 2

_NUMERIC_TYPES = ("integer", "float")
# Values are only listed for low-cardinality columns, never for identifiers,
# emails, names or free text, so the report does not leak personal data.
_SHOW_VALUES = ("categorical", "binary_flag", "constant")
_CORRELATION_EXCLUDED = ("identifier", "constant", "empty", "mixed")


def _clean(value: Any, digits: int = 6) -> float | None:
    """Round a number for JSON; NaN and infinity become None."""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def _ratio(part: int, total: int) -> float:
    if total == 0:
        return 0.0
    return _clean(part / total) or 0.0


def missing_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean matrix of missing values (True = missing), used by the plots."""
    return df.isna()


def cardinality_label(n_unique: int, non_null: int) -> str:
    """Describe how many distinct values a column holds."""
    if non_null == 0:
        return "empty"
    if n_unique <= 1:
        return "constant"
    ratio = n_unique / non_null
    if ratio == 1:
        return "unique"
    if n_unique <= LOW_CARDINALITY_MAX:
        return "low"
    return "high" if ratio >= HIGH_CARDINALITY_RATIO else "medium"


def numeric_stats(series: pd.Series, bins: int = DEFAULT_BINS) -> dict[str, Any]:
    """Summary statistics, IQR outlier count and histogram of a numeric column."""
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    values = values[np.isfinite(values)]
    if values.empty:
        return {}
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    outliers = 0
    if iqr > 0:
        outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
    counts, edges = np.histogram(values, bins=bins)
    return {
        "min": _clean(values.min()),
        "max": _clean(values.max()),
        "mean": _clean(values.mean()),
        "median": _clean(median),
        "std": _clean(values.std()),
        "q1": _clean(q1),
        "q3": _clean(q3),
        "n_outliers_iqr": outliers,
        "histogram": {
            "bin_edges": [_clean(edge) for edge in edges],
            "counts": [int(count) for count in counts],
        },
    }


def top_value_counts(series: pd.Series, n: int = TOP_VALUES) -> list[dict[str, Any]]:
    """Most frequent values of a low-cardinality column."""
    counts = series.value_counts(dropna=True).head(n)
    return [
        {"value": value.item() if isinstance(value, np.generic) else value,
         "count": int(count)}
        for value, count in counts.items()
    ]


def type_issues(
    df: pd.DataFrame, meta: dict[str, dict[str, Any]]
) -> list[dict[str, str]]:
    """Columns whose stored type is inconsistent with their content."""
    issues: list[dict[str, str]] = []
    for position, (name, info) in enumerate(meta.items()):
        if info["mixed_types"]:
            issues.append({"column": name, "issue": "mixed_types"})
        if info["numeric_stored_as_string"]:
            issues.append({"column": name, "issue": "numeric_stored_as_string"})
        is_datetime = ptypes.is_datetime64_any_dtype(df.iloc[:, position])
        if info["inferred_type"] == "datetime" and not is_datetime:
            issues.append({"column": name, "issue": "datetime_stored_as_string"})
    return issues


def correlation_summary(
    df: pd.DataFrame,
    meta: dict[str, dict[str, Any]],
    method: str = DEFAULT_CORRELATION_METHOD,
    top_n: int = DEFAULT_TOP_PAIRS,
) -> dict[str, Any]:
    """Strongest pairwise correlations between numeric columns."""
    positions = [
        position
        for position, info in enumerate(meta.values())
        if ptypes.is_numeric_dtype(df.iloc[:, position])
        and not ptypes.is_bool_dtype(df.iloc[:, position])
        and info["semantic_type"] not in _CORRELATION_EXCLUDED
    ]
    summary: dict[str, Any] = {
        "method": method,
        "n_columns": len(positions),
        "top_pairs": [],
    }
    if len(positions) < MIN_CORRELATION_COLUMNS:
        return summary
    corr = df.iloc[:, positions].corr(method=method)
    names = [str(name) for name in corr.columns]
    matrix = corr.to_numpy(dtype=float)
    rows, cols = np.triu_indices_from(matrix, k=1)
    pairs = [
        (abs(matrix[i, j]), i, j)
        for i, j in zip(rows, cols, strict=True)
        if np.isfinite(matrix[i, j])
    ]
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    summary["top_pairs"] = [
        {"columns": [names[i], names[j]], "value": _clean(matrix[i, j])}
        for _, i, j in pairs[:top_n]
    ]
    return summary


def _profile_column(
    series: pd.Series, info: dict[str, Any], n_rows: int, bins: int
) -> dict[str, Any]:
    missing = n_rows - info["non_null_count"]
    entry: dict[str, Any] = {
        **info,
        "missing_count": missing,
        "missing_ratio": _ratio(missing, n_rows),
        "cardinality": cardinality_label(info["n_unique"], info["non_null_count"]),
        "stats": {},
    }
    if info["inferred_type"] in _NUMERIC_TYPES:
        entry["stats"] = numeric_stats(series, bins)
    if info["semantic_type"] in _SHOW_VALUES:
        entry["top_values"] = top_value_counts(series)
    return entry


def missing_summary(
    columns: dict[str, dict[str, Any]], n_rows: int, threshold: float
) -> dict[str, Any]:
    """Global missing ratio and the columns above the warning threshold."""
    total_missing = sum(entry["missing_count"] for entry in columns.values())
    return {
        "total_ratio": _ratio(total_missing, n_rows * len(columns)),
        "threshold": threshold,
        "columns_above_threshold": [
            name for name, entry in columns.items()
            if entry["missing_ratio"] > threshold
        ],
    }


def build_profile(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    dataset_name: str | None = None,
    sample_size: int = 10_000,
) -> dict[str, Any]:
    """Profile ``df`` and return the statistical sections of the report.

    Raises:
        ValueError: the DataFrame has duplicate column names.
    """
    if df.columns.has_duplicates:
        raise ValueError("Duplicate column names are not supported")
    settings = (config or {}).get("profiler", {})
    threshold = float(
        settings.get("missing_threshold_warning", DEFAULT_MISSING_THRESHOLD)
    )
    method = settings.get("correlation_method", DEFAULT_CORRELATION_METHOD)
    top_n = int(settings.get("top_correlation_pairs", DEFAULT_TOP_PAIRS))
    bins = int(settings.get("histogram_bins", DEFAULT_BINS))

    n_rows, n_columns = df.shape
    meta = infer_column_types(df, sample_size=sample_size)
    columns = {
        name: _profile_column(df.iloc[:, position], info, n_rows, bins)
        for position, (name, info) in enumerate(meta.items())
    }
    report = {
        "report_version": REPORT_VERSION,
        "dataset": {"name": dataset_name, "n_rows": n_rows, "n_columns": n_columns},
        "columns": columns,
        "missing": missing_summary(columns, n_rows, threshold),
        "type_issues": type_issues(df, meta),
        "correlations": correlation_summary(df, meta, method, top_n),
        "findings": detect_findings(df, columns, config),
    }
    logger.info("Profiled %d rows and %d columns", n_rows, n_columns)
    return report
