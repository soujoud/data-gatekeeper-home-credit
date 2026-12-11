"""Feature transformation engine: domain feature extraction, scaling, and encoding."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def transform_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply optional feature extraction, numeric scaling, and categorical encoding."""
    transformed = df.copy(deep=True)
    cleaner_cfg = (config or {}).get("cleaner", {}) or {}
    transform_cfg = cleaner_cfg.get("transform", {}) or {}

    extract_features = bool(transform_cfg.get("extract_domain_features", True))
    scaling_method = str(transform_cfg.get("scaling", "none")).lower()
    encoding_method = str(transform_cfg.get("encoding", "none")).lower()

    created_features: list[str] = []

    if extract_features:
        if "DAYS_BIRTH" in transformed.columns and "AGE_YEARS" not in transformed.columns:
            days_birth = pd.to_numeric(transformed["DAYS_BIRTH"], errors="coerce")
            transformed["AGE_YEARS"] = np.round(np.abs(days_birth) / 365.25, 2)
            created_features.append("AGE_YEARS")

        if "DAYS_EMPLOYED" in transformed.columns and "EMPLOYED_YEARS" not in transformed.columns:
            days_emp = pd.to_numeric(transformed["DAYS_EMPLOYED"], errors="coerce")
            transformed["EMPLOYED_YEARS"] = np.round(np.abs(days_emp) / 365.25, 2)
            created_features.append("EMPLOYED_YEARS")

        if (
            {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(transformed.columns)
            and "CREDIT_INCOME_RATIO" not in transformed.columns
        ):
            credit = pd.to_numeric(transformed["AMT_CREDIT"], errors="coerce")
            income = pd.to_numeric(transformed["AMT_INCOME_TOTAL"], errors="coerce")
            ratio = np.where(income > 0, credit / income, np.nan)
            transformed["CREDIT_INCOME_RATIO"] = np.round(ratio, 4)
            created_features.append("CREDIT_INCOME_RATIO")

        if (
            {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(transformed.columns)
            and "ANNUITY_INCOME_RATIO" not in transformed.columns
        ):
            annuity = pd.to_numeric(transformed["AMT_ANNUITY"], errors="coerce")
            income = pd.to_numeric(transformed["AMT_INCOME_TOTAL"], errors="coerce")
            ratio = np.where(income > 0, annuity / income, np.nan)
            transformed["ANNUITY_INCOME_RATIO"] = np.round(ratio, 4)
            created_features.append("ANNUITY_INCOME_RATIO")

    scaled_cols: list[str] = []
    if scaling_method in {"standard", "minmax"}:
        num_cols = [
            c
            for c in transformed.select_dtypes(include=[np.number]).columns
            if not c.startswith("SK_ID") and c != "TARGET"
        ]
        if num_cols:
            scaler = StandardScaler() if scaling_method == "standard" else MinMaxScaler()
            transformed[num_cols] = scaler.fit_transform(transformed[num_cols].astype(float))
            scaled_cols = num_cols

    encoded_cols: list[str] = []
    if encoding_method == "one_hot":
        cat_cols = [
            c
            for c in transformed.select_dtypes(include=["object", "string", "category"]).columns
        ]
        if cat_cols:
            transformed = pd.get_dummies(transformed, columns=cat_cols, dtype=int)
            encoded_cols = cat_cols

    log = {
        "step": "transform_features",
        "created_features": created_features,
        "scaling": scaling_method,
        "scaled_columns_count": len(scaled_cols),
        "encoding": encoding_method,
        "encoded_columns": encoded_cols,
    }
    return transformed, log
