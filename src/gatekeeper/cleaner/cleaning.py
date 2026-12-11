"""Data cleaning pipeline: sentinels, normalisation, and exact/fuzzy deduplication."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from gatekeeper.cleaner.schema import _extract_sentinel_sets

_MULTI_SPACE_RE = re.compile(r"\s+")


def replace_sentinels(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replace configured numeric and string sentinel values with NaN without mutating df."""
    cleaned = df.copy(deep=True)
    num_sentinels, str_sentinels = _extract_sentinel_sets(config)

    replacements_by_col: dict[str, int] = {}
    total_replaced = 0

    for col in cleaned.columns:
        series = cleaned[col]
        if pd.api.types.is_numeric_dtype(series):
            if not num_sentinels:
                continue
            mask = series.isin(num_sentinels)
            count = int(mask.sum())
            if count > 0:
                cleaned.loc[mask, col] = np.nan
                replacements_by_col[col] = count
                total_replaced += count
        else:
            if not str_sentinels:
                continue
            as_str = series.where(series.notna(), other=None)
            mask = as_str.map(lambda v: isinstance(v, str) and v.strip() in str_sentinels)
            count = int(mask.sum())
            if count > 0:
                cleaned.loc[mask, col] = np.nan
                replacements_by_col[col] = count
                total_replaced += count

    log = {
        "step": "replace_sentinels",
        "total_replaced": total_replaced,
        "columns_affected": replacements_by_col,
    }
    return cleaned, log


def normalize_columns(
    df: pd.DataFrame,
    schema: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardise strings, dates, categories, and numeric-as-string columns."""
    normalized = df.copy(deep=True)
    schema_cols = (schema or {}).get("columns", {})
    normalized_cols: list[str] = []

    for col in normalized.columns:
        series = normalized[col]
        spec = schema_cols.get(col, {})
        expected_type = spec.get("expected_type")
        semantic_type = spec.get("semantic_type")
        expected_fmt = spec.get("expected_format")

        if expected_type in {"integer", "float"} and not pd.api.types.is_numeric_dtype(series):
            coerced = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
            if coerced.notna().sum() >= series.notna().sum() * 0.8:
                normalized[col] = coerced
                normalized_cols.append(col)
                continue

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            before = series.copy()
            s = series.map(
                lambda v: _MULTI_SPACE_RE.sub(" ", v.strip()) if isinstance(v, str) else v
            )

            if expected_fmt in {"iso_date", "slash_date"} or semantic_type == "date":
                parsed = pd.to_datetime(s, errors="coerce", format="mixed")
                if parsed.notna().sum() >= s.notna().sum() * 0.8:
                    s = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), other=np.nan)
            elif semantic_type in {"categorical", "binary_flag"}:
                allowed = spec.get("allowed_categories") or []
                upper_map = {str(a).upper(): str(a) for a in allowed}
                if upper_map:
                    s = s.map(
                        lambda v, umap=upper_map: umap.get(v.upper(), v)
                        if isinstance(v, str)
                        else v
                    )

            normalized[col] = s
            if not s.equals(before):
                normalized_cols.append(col)

    log = {
        "step": "normalize_columns",
        "columns_normalized": normalized_cols,
        "n_columns_normalized": len(normalized_cols),
    }
    return normalized, log


def _row_signature(row: tuple[Any, ...]) -> str:
    return " | ".join("" if pd.isna(v) else str(v).strip().lower() for v in row)


def remove_duplicates(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fuzzy: bool = True,
    subset_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact duplicates and blocked fuzzy duplicates using rapidfuzz."""
    cleaner_cfg = (config or {}).get("cleaner", {}) or {}
    threshold = float(cleaner_cfg.get("duplicate_threshold", 0.90)) * 100.0

    rows_before = len(df)
    deduped = df.drop_duplicates(subset=subset_cols, keep="first").copy()
    exact_removed = rows_before - len(deduped)

    fuzzy_removed = 0
    str_cols = [
        c
        for c in (subset_cols or list(deduped.columns))
        if c in deduped.columns
        and (
            pd.api.types.is_object_dtype(deduped[c])
            or pd.api.types.is_string_dtype(deduped[c])
        )
    ]

    if fuzzy and str_cols and len(deduped) > 1:
        keep_mask = np.ones(len(deduped), dtype=bool)
        signatures = [
            _row_signature(row)
            for row in deduped[str_cols].itertuples(index=False, name=None)
        ]

        # Group indices by first 2 non-empty characters for scalable blocking
        buckets: dict[str, list[int]] = {}
        for idx, sig in enumerate(signatures):
            stripped = sig.replace("|", "").strip()
            if not stripped:
                continue
            key = stripped[:2]
            buckets.setdefault(key, []).append(idx)

        for indices in buckets.values():
            if len(indices) < 2:
                continue
            # Cap per-bucket comparisons to remain O(N) on huge tables
            window = indices[:250]
            for pos_i in range(len(window)):
                idx_i = window[pos_i]
                if not keep_mask[idx_i]:
                    continue
                sig_i = signatures[idx_i]
                for pos_j in range(pos_i + 1, len(window)):
                    idx_j = window[pos_j]
                    if not keep_mask[idx_j]:
                        continue
                    score = fuzz.token_sort_ratio(sig_i, signatures[idx_j])
                    if score >= threshold:
                        keep_mask[idx_j] = False
                        fuzzy_removed += 1

        deduped = deduped.loc[keep_mask].copy()

    deduped = deduped.reset_index(drop=True)
    log = {
        "step": "remove_duplicates",
        "rows_before": rows_before,
        "rows_after": len(deduped),
        "exact_duplicates_removed": exact_removed,
        "fuzzy_duplicates_removed": fuzzy_removed,
        "total_duplicates_removed": exact_removed + fuzzy_removed,
        "fuzzy_threshold": round(threshold / 100.0, 4),
    }
    return deduped, log
