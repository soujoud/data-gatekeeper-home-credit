"""Statistical and ML-based missing value imputation (KNN, Iterative, Regression, Median/Mode)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge


def impute_missing_values(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    schema: dict[str, Any] | None = None,
    max_ml_rows: int = 50_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute numeric and categorical missing values according to config without mutating df."""
    imputed = df.copy(deep=True)
    cleaner_cfg = (config or {}).get("cleaner", {}) or {}
    imp_cfg = cleaner_cfg.get("imputation", {}) or {}

    num_strategy = str(imp_cfg.get("numeric_strategy", "knn")).lower()
    knn_neighbors = int(imp_cfg.get("knn_neighbors", 5))
    cat_strategy = str(imp_cfg.get("categorical_strategy", "most_frequent")).lower()

    schema_cols = (schema or {}).get("columns", {})
    id_cols = {
        col
        for col, spec in schema_cols.items()
        if spec.get("semantic_type") == "identifier"
    }

    missing_before = int(imputed.isna().sum().sum())
    imputed_by_col: dict[str, int] = {}

    num_cols = [
        c
        for c in imputed.select_dtypes(include=[np.number]).columns
        if c not in id_cols and not imputed[c].isna().all()
    ]
    cat_cols = [
        c
        for c in imputed.columns
        if c not in num_cols and c not in id_cols and not imputed[c].isna().all()
    ]

    applied_num_strategy = num_strategy
    if num_cols and imputed[num_cols].isna().any().any():
        num_data = imputed[num_cols].astype(float)

        if num_strategy == "knn":
            effective_k = max(1, min(knn_neighbors, len(num_data) - 1))
            if effective_k < 1 or len(num_data) < 2:
                imputer = SimpleImputer(strategy="median")
                applied_num_strategy = "median"
                filled = imputer.fit_transform(num_data)
            else:
                from joblib import Parallel, cpu_count, delayed

                imputer = KNNImputer(n_neighbors=effective_k)
                if len(num_data) > max_ml_rows:
                    sample = num_data.sample(n=max_ml_rows, random_state=random_state)
                    imputer.fit(sample)
                    n_chunks = max(1, cpu_count())
                    chunks = np.array_split(np.arange(len(num_data)), n_chunks)
                    parts = Parallel(n_jobs=n_chunks)(
                        delayed(imputer.transform)(num_data.iloc[c]) for c in chunks
                    )
                    filled = np.vstack(parts)
                else:
                    filled = imputer.fit_transform(num_data)
        elif num_strategy in {"iterative", "regression"}:
            imputer = IterativeImputer(
                estimator=BayesianRidge(),
                max_iter=10,
                random_state=random_state,
            )
            if len(num_data) > max_ml_rows:
                sample = num_data.sample(n=max_ml_rows, random_state=random_state)
                imputer.fit(sample)
                filled = imputer.transform(num_data)
            else:
                filled = imputer.fit_transform(num_data)
        elif num_strategy == "mean":
            imputer = SimpleImputer(strategy="mean")
            filled = imputer.fit_transform(num_data)
        else:
            imputer = SimpleImputer(strategy="median")
            applied_num_strategy = "median"
            filled = imputer.fit_transform(num_data)

        filled_df = pd.DataFrame(filled, columns=num_cols, index=imputed.index)
        for col in num_cols:
            n_missing = int(imputed[col].isna().sum())
            if n_missing > 0:
                if schema_cols.get(col, {}).get("expected_type") == "integer":
                    imputed[col] = np.round(filled_df[col]).astype("Int64")
                else:
                    imputed[col] = filled_df[col]
                imputed_by_col[col] = n_missing

    if cat_cols and imputed[cat_cols].isna().any().any():
        cat_imputer = SimpleImputer(
            strategy="constant" if cat_strategy == "constant" else "most_frequent",
            fill_value="Missing",
        )
        cat_filled = cat_imputer.fit_transform(imputed[cat_cols].astype(object))
        cat_filled_df = pd.DataFrame(cat_filled, columns=cat_cols, index=imputed.index)
        for col in cat_cols:
            n_missing = int(imputed[col].isna().sum())
            if n_missing > 0:
                imputed[col] = cat_filled_df[col]
                imputed_by_col[col] = n_missing

    missing_after = int(imputed.isna().sum().sum())
    log = {
        "step": "impute_missing_values",
        "numeric_strategy": applied_num_strategy,
        "categorical_strategy": cat_strategy,
        "missing_cells_before": missing_before,
        "missing_cells_after": missing_after,
        "cells_imputed": missing_before - missing_after,
        "imputed_by_column": imputed_by_col,
    }
    return imputed, log
