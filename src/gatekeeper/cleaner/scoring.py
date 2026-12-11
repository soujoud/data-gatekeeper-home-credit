"""Deterministic data-quality scoring before and after cleaning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gatekeeper.cleaner.schema import (
    _extract_sentinel_sets,
    evaluate_schema_compliance,
    infer_cleaning_schema,
)


def _completeness_ratio(df: pd.DataFrame, config: dict[str, Any] | None) -> float:
    """Fraction of cells that are neither null nor configured sentinel values."""
    if df.empty or df.shape[1] == 0:
        return 1.0

    num_sentinels, str_sentinels = _extract_sentinel_sets(config)
    total_cells = df.shape[0] * df.shape[1]
    bad_cells = int(df.isna().sum().sum())

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        if pd.api.types.is_numeric_dtype(series):
            if num_sentinels:
                bad_cells += int(series.isin(num_sentinels).sum())
        else:
            if str_sentinels:
                bad_cells += int(series.astype(str).str.strip().isin(str_sentinels).sum())

    return max(0.0, 1.0 - (bad_cells / total_cells))


def _uniqueness_ratio(df: pd.DataFrame) -> float:
    """Fraction of non-duplicate rows."""
    if df.empty:
        return 1.0
    n_dups = int(df.duplicated().sum())
    return max(0.0, 1.0 - (n_dups / len(df)))


def _consistency_ratio(df: pd.DataFrame) -> float:
    """Fraction of numeric cells within 3.5 modified Z-scores (MAD-based)."""
    if df.empty:
        return 1.0

    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return 1.0

    total_num_cells = 0
    outlier_cells = 0
    for col in num_cols:
        s = df[col].dropna().astype(float)
        if len(s) < 5:
            continue
        total_num_cells += len(s)
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med)))
        if mad > 0:
            mod_z = 0.6745 * np.abs(s - med) / mad
            outlier_cells += int((mod_z > 3.5).sum())

    if total_num_cells == 0:
        return 1.0
    return max(0.0, 1.0 - (outlier_cells / total_num_cells))


def compute_quality_score(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic 0-100 data quality score across 4 dimensions."""
    resolved_schema = schema if schema is not None else infer_cleaning_schema(df, config)
    completeness = _completeness_ratio(df, config)
    uniqueness = _uniqueness_ratio(df)
    validity = evaluate_schema_compliance(df, resolved_schema, config)["compliance_ratio"]
    consistency = _consistency_ratio(df)

    weighted = (
        0.35 * completeness
        + 0.20 * uniqueness
        + 0.30 * validity
        + 0.15 * consistency
    ) * 100.0

    return {
        "overall_score": round(float(weighted), 2),
        "dimensions": {
            "completeness": round(float(completeness * 100.0), 2),
            "uniqueness": round(float(uniqueness * 100.0), 2),
            "validity": round(float(validity * 100.0), 2),
            "consistency": round(float(consistency * 100.0), 2),
        },
        "row_count": len(df),
        "column_count": df.shape[1],
    }


def compare_quality_scores(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute quality scores before and after cleaning, returning score_before, score_after, and delta."""
    resolved_schema = schema if schema is not None else infer_cleaning_schema(before_df, config)
    before = compute_quality_score(before_df, config, schema=resolved_schema)
    after = compute_quality_score(after_df, config, schema=resolved_schema)
    delta = round(float(after["overall_score"] - before["overall_score"]), 2)

    return {
        "score_before": before["overall_score"],
        "score_after": after["overall_score"],
        "quality_delta": delta,
        "before_breakdown": before,
        "after_breakdown": after,
    }
