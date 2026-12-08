import json

import pandas as pd
import pytest

from gatekeeper.profiler.engine import build_profile
from gatekeeper.profiler.rules import detect_findings, load_settings

N = 40
CONFIG = {
    "profiler": {
        "missing_threshold_warning": 0.4,
        "sensitive_keywords": [
            "GENDER", "BIRTH", "INCOME", "FAMILY", "EMAIL", "PHONE", "IBAN",
        ],
        "sentinel_values": [365243, "XNA"],
    }
}


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(100001, 100001 + N),
            "DAYS_EMPLOYED": [365243 if i % 5 == 0 else -(500 + i) for i in range(N)],
            "DAYS_BIRTH": [-(9000 + 50 * i) for i in range(N)],
            "AMT_INCOME_TOTAL": [20000.0 + 1000 * i for i in range(N)],
            "DAYS_LAST_PHONE_CHANGE": [-(10 * i) for i in range(N)],
            "PHONE_NUMBER": [612345678 + i for i in range(N)],
            "CODE_GENDER": ["F", "M", "XNA", "F"] * (N // 4),
            "FLAG_EMAIL": [0, 1] * (N // 2),
            "contact_email": [f"user{i}@example.com" for i in range(N)],
            "customer_phone": [
                f"+33 6 12 34 {i:02d} 56" if i % 2 == 0 else f"06.12.34.{i:02d}.56"
                for i in range(N)
            ],
            "signup_date": [
                f"2024-01-{(i % 28) + 1:02d}" if i % 2 == 0 else f"{(i % 28) + 1:02d}/01/2024"
                for i in range(N)
            ],
            "SPARSE": [None if i < 30 else float(i * i) for i in range(N)],
            "constant_col": ["A"] * N,
            "empty_col": [None] * N,
            "outlier_col": [10 + (i % 3) for i in range(34)] + [1000] * 6,
        }
    )


@pytest.fixture
def findings(df):
    return build_profile(df, CONFIG)["findings"]


def _of(findings, column, kind):
    return [f for f in findings if f["column"] == column and f["type"] == kind]


def test_numeric_sentinel(findings):
    (found,) = _of(findings, "DAYS_EMPLOYED", "sentinel_value")
    assert found["severity"] == "high"
    assert found["detail"] == {"value": 365243, "count": 8, "ratio": 0.2}


def test_text_sentinel_is_disguised_missing(findings):
    (found,) = _of(findings, "CODE_GENDER", "disguised_missing")
    assert found["detail"]["value"] == "XNA"
    assert found["detail"]["count"] == 10
    assert not _of(findings, "CODE_GENDER", "sentinel_value")
    assert not _of(findings, "DAYS_EMPLOYED", "disguised_missing")


def test_per_column_sentinels(df):
    config = {"profiler": {"sentinel_values": {"DAYS_EMPLOYED": [365243]}}}
    found = build_profile(df, config)["findings"]
    assert _of(found, "DAYS_EMPLOYED", "sentinel_value")
    assert not _of(found, "CODE_GENDER", "disguised_missing")


def test_no_sentinel_rule_without_configuration(df):
    found = build_profile(df)["findings"]
    assert not [f for f in found if f["type"] in ("sentinel_value", "disguised_missing")]


def test_sensitive_attributes(findings):
    flagged = {f["column"] for f in findings if f["type"] == "sensitive_attribute"}
    assert flagged == {"CODE_GENDER", "DAYS_BIRTH", "AMT_INCOME_TOTAL"}


def test_potential_pii_by_values_and_by_name(findings):
    pii = {f["column"] for f in findings if f["type"] == "potential_pii"}
    assert pii == {"contact_email", "customer_phone", "PHONE_NUMBER"}
    (email,) = _of(findings, "contact_email", "potential_pii")
    assert email["detail"] == {"match": "values", "kind": "email"}
    (phone,) = _of(findings, "customer_phone", "potential_pii")
    assert phone["detail"] == {"match": "name", "kind": "phone"}
    assert phone["severity"] == "high"


def test_name_only_pii_match_is_medium_severity(findings):
    (number,) = _of(findings, "PHONE_NUMBER", "potential_pii")
    assert number["severity"] == "medium"
    assert number["detail"] == {"match": "name", "keyword": "PHONE"}


def test_a_duration_with_phone_in_its_name_is_not_pii(findings):
    assert not _of(findings, "DAYS_LAST_PHONE_CHANGE", "potential_pii")


def test_flag_columns_are_not_pii(findings):
    assert not [f for f in findings if f["column"] == "FLAG_EMAIL"]


def test_inconsistent_formats(findings):
    flagged = {f["column"] for f in findings if f["type"] == "inconsistent_format"}
    assert flagged == {"customer_phone", "signup_date"}
    (date,) = _of(findings, "signup_date", "inconsistent_format")
    assert date["detail"]["n_formats"] == 2
    assert date["detail"]["dominant_share"] == 0.5
    assert set(date["detail"]["formats"]) == {"9-9-9", "9/9/9"}


def test_completeness_findings(findings):
    (sparse,) = _of(findings, "SPARSE", "high_missing")
    assert sparse["severity"] == "high"
    assert _of(findings, "empty_col", "empty_column")
    assert not _of(findings, "empty_col", "high_missing")
    assert _of(findings, "constant_col", "constant_column")


def test_outlier_findings(findings):
    (found,) = _of(findings, "outlier_col", "extreme_outliers")
    assert found["detail"]["n_outliers"] == 6
    assert not _of(findings, "AMT_INCOME_TOTAL", "extreme_outliers")


def test_findings_are_sorted_by_severity(findings):
    ranks = [{"high": 0, "medium": 1, "low": 2}[f["severity"]] for f in findings]
    assert ranks == sorted(ranks)


def test_findings_never_contain_raw_values(findings):
    text = json.dumps(findings)
    assert "@example.com" not in text
    assert "+33 6 12" not in text


def test_findings_are_deterministic_and_json_serialisable(df):
    first = build_profile(df, CONFIG)["findings"]
    assert first == build_profile(df, CONFIG)["findings"]
    assert json.loads(json.dumps(first)) == first


def test_dataframe_is_not_modified(df):
    before = df.copy()
    build_profile(df, CONFIG)
    pd.testing.assert_frame_equal(df, before)


def test_empty_dataframe_has_no_findings():
    assert detect_findings(pd.DataFrame(), {}) == []


def test_settings_split_legacy_keywords_into_pii_and_sensitive():
    settings = load_settings(CONFIG)
    assert settings.pii_keywords == {"EMAIL", "PHONE", "IBAN"}
    assert settings.sensitive_keywords == {"GENDER", "BIRTH", "INCOME", "FAMILY"}


def test_explicit_keyword_lists_override_legacy_ones():
    config = {"profiler": {"pii_keywords": ["ssn"], "sensitive_attributes": ["race"]}}
    settings = load_settings(config)
    assert settings.pii_keywords == {"SSN"}
    assert settings.sensitive_keywords == {"RACE"}
