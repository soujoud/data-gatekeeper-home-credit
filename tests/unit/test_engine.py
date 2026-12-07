import json

import pandas as pd
import pytest

from gatekeeper.profiler.engine import build_profile, cardinality_label, missing_matrix

N = 40


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(100001, 100001 + N),
            "TARGET": [0, 1] * (N // 2),
            "AMT_INCOME": [20000.0 + 1000 * i for i in range(N)],
            "AMT_CREDIT": [60000.0 + 3100 * i for i in range(N)],
            "DAYS_EMPLOYED": [365243 if i % 5 == 0 else -(500 + i) for i in range(N)],
            "CODE_GENDER": ["F", "M", "XNA", "F"] * (N // 4),
            "SPARSE": [None if i < 30 else float(i * i) for i in range(N)],
            "mixed_col": ["12", "abc"] * (N // 2),
            "signup_date": [f"2024-01-{(i % 28) + 1:02d}" for i in range(N)],
            "contact_email": [f"user{i}@example.com" for i in range(N)],
            "constant_col": ["A"] * N,
        }
    )


@pytest.fixture
def report(df):
    return build_profile(df, dataset_name="synthetic.csv")


def test_report_structure(df, report):
    assert set(report) == {
        "report_version",
        "dataset",
        "columns",
        "missing",
        "type_issues",
        "correlations",
        "findings",
    }
    assert report["dataset"] == {
        "name": "synthetic.csv",
        "n_rows": N,
        "n_columns": df.shape[1],
    }
    assert list(report["columns"]) == list(df.columns)


def test_missing_values(report):
    sparse = report["columns"]["SPARSE"]
    assert sparse["missing_count"] == 30
    assert sparse["missing_ratio"] == 0.75
    assert report["missing"]["columns_above_threshold"] == ["SPARSE"]
    assert report["missing"]["total_ratio"] == pytest.approx(30 / (N * 11), abs=1e-6)


def test_custom_missing_threshold(df):
    config = {"profiler": {"missing_threshold_warning": 0.8}}
    report = build_profile(df, config)
    assert report["missing"]["columns_above_threshold"] == []
    assert report["missing"]["threshold"] == 0.8


def test_numeric_stats_expose_the_sentinel(report):
    stats = report["columns"]["DAYS_EMPLOYED"]["stats"]
    assert stats["max"] == 365243
    assert stats["min"] == -539
    assert stats["n_outliers_iqr"] == 8
    assert sum(stats["histogram"]["counts"]) == N


def test_values_only_for_low_cardinality_columns(report):
    gender = report["columns"]["CODE_GENDER"]["top_values"]
    assert gender[0] == {"value": "F", "count": 20}
    assert sum(item["count"] for item in gender) == N
    assert "top_values" not in report["columns"]["contact_email"]
    assert "top_values" not in report["columns"]["SK_ID_CURR"]


@pytest.mark.parametrize(
    ("column", "label"),
    [
        ("SK_ID_CURR", "unique"),
        ("CODE_GENDER", "low"),
        ("TARGET", "low"),
        ("constant_col", "constant"),
    ],
)
def test_cardinality_labels(report, column, label):
    assert report["columns"][column]["cardinality"] == label


def test_cardinality_label_edges():
    assert cardinality_label(0, 0) == "empty"
    assert cardinality_label(100, 150) == "high"
    assert cardinality_label(30, 1000) == "medium"


def test_type_issues(report):
    issues = report["type_issues"]
    assert {"column": "mixed_col", "issue": "mixed_types"} in issues
    assert {"column": "signup_date", "issue": "datetime_stored_as_string"} in issues


def test_correlations(report):
    corr = report["correlations"]
    assert corr["method"] == "pearson"
    pairs = [(set(p["columns"]), p["value"]) for p in corr["top_pairs"]]
    assert ({"AMT_INCOME", "AMT_CREDIT"}, pytest.approx(1.0)) in pairs
    used = set().union(*(columns for columns, _ in pairs))
    assert "SK_ID_CURR" not in used
    assert "CODE_GENDER" not in used


def test_report_is_json_serialisable(report):
    assert json.loads(json.dumps(report)) == report


def test_report_is_deterministic(df):
    assert build_profile(df) == build_profile(df)


def test_dataframe_is_not_modified(df):
    before = df.copy()
    build_profile(df)
    pd.testing.assert_frame_equal(df, before)


def test_empty_dataframe():
    report = build_profile(pd.DataFrame())
    assert report["dataset"]["n_rows"] == 0
    assert report["columns"] == {}
    assert report["missing"]["total_ratio"] == 0.0


def test_duplicate_column_names_are_rejected():
    data = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="Duplicate"):
        build_profile(data)


def test_missing_matrix(df):
    matrix = missing_matrix(df)
    assert matrix.shape == df.shape
    assert int(matrix["SPARSE"].sum()) == 30
