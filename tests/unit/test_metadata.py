import pandas as pd
import pytest

from gatekeeper.profiler.metadata import infer_column_types

N = 40


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(100001, 100001 + N),
            "TARGET": [0, 1] * (N // 2),
            "AMT_INCOME_TOTAL": [20000.0 + 1000 * i for i in range(N)],
            "DAYS_BIRTH": [-10000 - 100 * i for i in range(N)],
            "DAYS_EMPLOYED": [365243 if i % 5 == 0 else -(500 + i) for i in range(N)],
            "CODE_GENDER": ["F", "M", "XNA", "F"] * (N // 4),
            "contact_email": [f"user{i}@example.com" for i in range(N)],
            "signup_date": [f"2024-01-{(i % 28) + 1:02d}" for i in range(N)],
            "created_at": pd.date_range("2024-01-01", periods=N),
            "customer_name": [f"Customer {i}" for i in range(N)],
            "mixed_col": ["12", "abc"] * (N // 2),
            "numeric_text": [str(i) for i in range(N)],
            "empty_col": [None] * N,
            "constant_col": ["A"] * N,
            "is_active": [True, False] * (N // 2),
        }
    )


@pytest.fixture
def meta(df):
    return infer_column_types(df)


@pytest.mark.parametrize(
    ("column", "inferred", "semantic"),
    [
        ("SK_ID_CURR", "integer", "identifier"),
        ("TARGET", "integer", "binary_flag"),
        ("AMT_INCOME_TOTAL", "float", "amount"),
        ("DAYS_BIRTH", "integer", "duration_days"),
        ("DAYS_EMPLOYED", "integer", "duration_days"),
        ("CODE_GENDER", "string", "categorical"),
        ("contact_email", "string", "email"),
        ("signup_date", "datetime", "date"),
        ("created_at", "datetime", "date"),
        ("customer_name", "string", "person_name"),
        ("numeric_text", "integer", "numeric"),
        ("constant_col", "string", "constant"),
        ("empty_col", "empty", "empty"),
        ("is_active", "boolean", "binary_flag"),
        ("mixed_col", "mixed", "mixed"),
    ],
)
def test_inferred_and_semantic_types(meta, column, inferred, semantic):
    assert meta[column]["inferred_type"] == inferred
    assert meta[column]["semantic_type"] == semantic


def test_mixed_and_numeric_text_flags(meta):
    assert meta["mixed_col"]["mixed_types"] is True
    assert meta["numeric_text"]["numeric_stored_as_string"] is True
    assert meta["TARGET"]["mixed_types"] is False
    assert meta["TARGET"]["numeric_stored_as_string"] is False


def test_counts(meta):
    assert meta["empty_col"]["non_null_count"] == 0
    assert meta["SK_ID_CURR"]["n_unique"] == N
    assert meta["CODE_GENDER"]["n_unique"] == 3


def test_every_column_is_described(df, meta):
    assert list(meta) == list(df.columns)


def test_dataframe_is_not_modified(df):
    before = df.copy()
    infer_column_types(df)
    pd.testing.assert_frame_equal(df, before)


def test_empty_dataframe():
    assert infer_column_types(pd.DataFrame()) == {}


def test_small_sample_keeps_value_based_types(df):
    meta = infer_column_types(df, sample_size=10)
    assert meta["contact_email"]["semantic_type"] == "email"
    assert meta["signup_date"]["semantic_type"] == "date"


def test_results_are_deterministic(df):
    assert infer_column_types(df, sample_size=10) == infer_column_types(
        df, sample_size=10
    )


def test_custom_name_hints_override_defaults():
    data = pd.DataFrame(
        {"cash_total": [1.5, 2.5, 3.5, 4.5], "AMT_X": [1.5, 2.5, 3.5, 4.5]}
    )
    meta = infer_column_types(data, name_hints={"amount": r"^cash_"})
    assert meta["cash_total"]["semantic_type"] == "amount"
    assert meta["AMT_X"]["semantic_type"] == "numeric"
