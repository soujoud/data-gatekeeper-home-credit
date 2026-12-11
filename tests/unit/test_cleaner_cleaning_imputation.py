import numpy as np
import pandas as pd

from gatekeeper.cleaner.cleaning import (
    normalize_columns,
    remove_duplicates,
    replace_sentinels,
)
from gatekeeper.cleaner.imputation import impute_missing_values
from gatekeeper.cleaner.schema import infer_cleaning_schema


def _sample_config(strategy: str = "knn") -> dict:
    return {
        "profiler": {
            "sentinel_values": [365243, "XNA"],
        },
        "cleaner": {
            "duplicate_threshold": 0.90,
            "custom_na_values": ["XNA", "Unknown", ""],
            "imputation": {
                "numeric_strategy": strategy,
                "knn_neighbors": 2,
                "categorical_strategy": "most_frequent",
            },
        },
    }


def test_replace_sentinels_does_not_mutate_input():
    df = pd.DataFrame(
        {
            "DAYS_EMPLOYED": [-1200, 365243, -500],
            "CODE_GENDER": ["F", "XNA", "Unknown"],
        }
    )
    original = df.copy(deep=True)
    cleaned, log = replace_sentinels(df, _sample_config())

    pd.testing.assert_frame_equal(df, original)
    assert cleaned["DAYS_EMPLOYED"].isna().sum() == 1
    assert cleaned["CODE_GENDER"].isna().sum() == 2
    assert log["total_replaced"] == 3


def test_normalize_columns_standardises_strings_dates_and_categories():
    baseline = pd.DataFrame(
        {
            "CODE_GENDER": ["F", "M", "F"],
            "APPLICATION_DATE": ["2026-01-10", "2026-02-15", "2026-03-20"],
        }
    )
    schema = infer_cleaning_schema(baseline, _sample_config())

    messy = pd.DataFrame(
        {
            "CODE_GENDER": ["  f ", "m", "  F  "],
            "APPLICATION_DATE": ["2026-01-10", "15/02/2026", "2026-03-20"],
        }
    )
    norm, log = normalize_columns(messy, schema)
    assert norm["CODE_GENDER"].tolist() == ["F", "M", "F"]
    assert norm["APPLICATION_DATE"].tolist() == ["2026-01-10", "2026-02-15", "2026-03-20"]
    assert log["n_columns_normalized"] == 2


def test_remove_duplicates_handles_exact_and_fuzzy_rows():
    df = pd.DataFrame(
        {
            "NAME_ORG": [
                "Business Entity Type 3",
                "Business Entity Type 3",
                "Business Entity Type 3.",
                "Self-employed",
            ],
            "AMT_CREDIT": [100000, 100000, 100000, 250000],
        }
    )
    deduped, log = remove_duplicates(df, _sample_config(), fuzzy=True)
    assert len(deduped) == 2
    assert log["exact_duplicates_removed"] == 1
    assert log["fuzzy_duplicates_removed"] == 1


def test_impute_missing_values_supports_knn_and_iterative():
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1001, 1002, 1003, 1004],
            "AMT_INCOME": [50000.0, 60000.0, np.nan, 80000.0],
            "DAYS_EMPLOYED": [-1000.0, -1200.0, -1400.0, -1600.0],
            "CODE_GENDER": ["F", "F", None, "M"],
        }
    )
    schema = infer_cleaning_schema(df, _sample_config("knn"))

    imp_knn, log_knn = impute_missing_values(df, _sample_config("knn"), schema=schema)
    assert imp_knn["AMT_INCOME"].isna().sum() == 0
    assert imp_knn["CODE_GENDER"].iloc[2] == "F"
    assert log_knn["numeric_strategy"] == "knn"
    assert log_knn["cells_imputed"] == 2

    imp_iter, log_iter = impute_missing_values(df, _sample_config("iterative"), schema=schema)
    assert imp_iter["AMT_INCOME"].isna().sum() == 0
    assert log_iter["numeric_strategy"] == "iterative"
