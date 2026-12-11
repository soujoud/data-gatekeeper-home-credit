"""Schema inference engine for expected types, numeric ranges, and formats."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from gatekeeper.profiler.metadata import infer_column_types

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SLASH_DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_IBAN_RE = re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$")
_PHONE_RE = re.compile(r"^\+?[0-9][0-9\s\-().]{6,18}[0-9]$")


def _extract_sentinel_sets(config: dict[str, Any] | None) -> tuple[set[float], set[str]]:
    """Return numeric and string sentinel sets from profiler + cleaner config."""
    cfg = config or {}
    profiler_cfg = cfg.get("profiler", {}) or {}
    cleaner_cfg = cfg.get("cleaner", {}) or {}

    raw_sentinels = list(profiler_cfg.get("sentinel_values", []) or []) + list(
        cleaner_cfg.get("custom_na_values", []) or []
    )

    num_sentinels: set[float] = set()
    str_sentinels: set[str] = set()
    for val in raw_sentinels:
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not np.isnan(float(val)):
            num_sentinels.add(float(val))
        else:
            str_sentinels.add(str(val).strip())
    return num_sentinels, str_sentinels


def _infer_format_pattern(series: pd.Series, semantic_type: str, str_sentinels: set[str]) -> str | None:
    """Infer an expected format identifier for string/date/PII columns."""
    if semantic_type == "email":
        return "email"
    if semantic_type == "iban":
        return "iban"
    if semantic_type == "phone":
        return "phone"

    clean = series.dropna().astype(str).str.strip()
    clean = clean[~clean.isin(str_sentinels)]
    if clean.empty:
        return None

    sample = clean.head(500)
    if sample.str.match(_ISO_DATE_RE).mean() >= 0.8:
        return "iso_date"
    if sample.str.match(_SLASH_DATE_RE).mean() >= 0.8:
        return "slash_date"
    return None


def _matches_format(value: str, expected_format: str) -> bool:
    if expected_format == "email":
        return bool(_EMAIL_RE.match(value))
    if expected_format == "iban":
        return bool(_IBAN_RE.match(value.replace(" ", "").upper()))
    if expected_format == "phone":
        return bool(_PHONE_RE.match(value))
    if expected_format == "iso_date":
        return bool(_ISO_DATE_RE.match(value))
    if expected_format == "slash_date":
        return bool(_SLASH_DATE_RE.match(value))
    return True


def infer_cleaning_schema(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    profiling_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer expected column types, valid numeric ranges, and formats without mutating df."""
    num_sentinels, str_sentinels = _extract_sentinel_sets(config)

    if profiling_report and isinstance(profiling_report.get("columns"), dict):
        type_map = {
            col: {
                "inferred_type": meta.get("inferred_type", "unknown"),
                "semantic_type": meta.get("semantic_type", "unknown"),
            }
            for col, meta in profiling_report["columns"].items()
        }
    else:
        type_map = infer_column_types(df)

    columns_schema: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        meta = type_map.get(col, {"inferred_type": "unknown", "semantic_type": "unknown"})
        expected_type = str(meta.get("inferred_type", "unknown"))
        semantic_type = str(meta.get("semantic_type", "unknown"))

        col_spec: dict[str, Any] = {
            "expected_type": expected_type,
            "semantic_type": semantic_type,
            "nullable": bool(series.isna().any()),
            "min": None,
            "max": None,
            "expected_format": None,
            "allowed_categories": None,
        }

        if expected_type in {"integer", "float"} or pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if num_sentinels:
                numeric = numeric[~numeric.isin(num_sentinels)]
            if not numeric.empty:
                col_spec["min"] = round(float(numeric.min()), 6)
                col_spec["max"] = round(float(numeric.max()), 6)
        else:
            fmt = _infer_format_pattern(series, semantic_type, str_sentinels)
            col_spec["expected_format"] = fmt
            if semantic_type in {"categorical", "binary_flag", "constant"}:
                clean_str = series.dropna().astype(str).str.strip()
                clean_str = clean_str[~clean_str.isin(str_sentinels)]
                unique_vals = sorted(clean_str.unique().tolist())
                if 0 < len(unique_vals) <= 50:
                    col_spec["allowed_categories"] = unique_vals

        columns_schema[col] = col_spec

    return {
        "n_columns": len(df.columns),
        "columns": columns_schema,
    }


def evaluate_schema_compliance(
    df: pd.DataFrame,
    schema: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate how well df conforms to an inferred cleaning schema."""
    num_sentinels, str_sentinels = _extract_sentinel_sets(config)
    schema_cols = schema.get("columns", {})
    if df.empty or not schema_cols:
        return {
            "compliance_ratio": 1.0,
            "total_checked_cells": 0,
            "total_violations": 0,
            "violations_by_column": {},
        }

    total_checked = 0
    total_violations = 0
    violations_by_col: dict[str, int] = {}

    for col, spec in schema_cols.items():
        if col not in df.columns:
            continue
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue

        expected_type = spec.get("expected_type")
        col_violations = 0

        if expected_type in {"integer", "float"}:
            numeric = pd.to_numeric(non_null, errors="coerce")
            bad_type = int(numeric.isna().sum())
            col_violations += bad_type

            valid_num = numeric.dropna()
            if num_sentinels:
                col_violations += int(valid_num.isin(num_sentinels).sum())
                valid_num = valid_num[~valid_num.isin(num_sentinels)]

            min_val = spec.get("min")
            max_val = spec.get("max")
            if min_val is not None:
                col_violations += int((valid_num < float(min_val)).sum())
            if max_val is not None:
                col_violations += int((valid_num > float(max_val)).sum())
        else:
            as_str = non_null.astype(str).str.strip()
            if str_sentinels:
                col_violations += int(as_str.isin(str_sentinels).sum())
                as_str = as_str[~as_str.isin(str_sentinels)]

            expected_fmt = spec.get("expected_format")
            if expected_fmt:
                col_violations += int(
                    (~as_str.map(lambda v, fmt=expected_fmt: _matches_format(v, fmt))).sum()
                )

            allowed = spec.get("allowed_categories")
            if allowed:
                col_violations += int((~as_str.isin(set(allowed))).sum())

        checked = len(non_null)
        total_checked += checked
        total_violations += col_violations
        if col_violations > 0:
            violations_by_col[col] = col_violations

    ratio = 1.0 if total_checked == 0 else max(0.0, 1.0 - (total_violations / total_checked))
    return {
        "compliance_ratio": round(float(ratio), 6),
        "total_checked_cells": total_checked,
        "total_violations": total_violations,
        "violations_by_column": violations_by_col,
    }
