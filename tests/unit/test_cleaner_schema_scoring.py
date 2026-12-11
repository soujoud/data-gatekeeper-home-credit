import numpy as np
import pandas as pd

from gatekeeper.cleaner.schema import evaluate_schema_compliance, infer_cleaning_schema
from gatekeeper.cleaner.scoring import compare_quality_scores, compute_quality_score


def _sample_config() -> dict:
    return {
        "profiler": {
            "sentinel_values": [365243, "XNA"],
        },
        "cleaner": {
            "custom_na_values": ["XNA", "Unknown", ""],
        },
    }


def test_infer_cleaning_schema_excludes_sentinels_from_range():
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1001, 1002, 1003, 1004],
            "DAYS_EMPLOYED": [-1200, -500, 365243, -2400],
            "CODE_GENDER": ["F", "M", "XNA", "F"],
            "EMAIL": ["a@test.com", "b@test.com", "c@test.com", "d@test.com"],
        }
    )
    original = df.copy(deep=True)
    schema = infer_cleaning_schema(df, _sample_config())

    pd.testing.assert_frame_equal(df, original)
    assert schema["n_columns"] == 4
    assert schema["columns"]["DAYS_EMPLOYED"]["min"] == -2400.0
    assert schema["columns"]["DAYS_EMPLOYED"]["max"] == -500.0
    assert schema["columns"]["CODE_GENDER"]["allowed_categories"] == ["F", "M"]
    assert schema["columns"]["EMAIL"]["expected_format"] == "email"


def test_evaluate_schema_compliance_detects_violations():
    baseline = pd.DataFrame(
        {
            "AMT_INCOME": [50000.0, 80000.0, 120000.0, 95000.0],
            "CODE_GENDER": ["F", "M", "F", "M"],
            "EMAIL": ["a@b.com", "c@d.com", "e@f.com", "g@h.com"],
        }
    )
    schema = infer_cleaning_schema(baseline, _sample_config())

    dirty = pd.DataFrame(
        {
            "AMT_INCOME": [-100.0, 80000.0, 120000.0, 95000.0],
            "CODE_GENDER": ["F", "XNA", "F", "OTHER"],
            "EMAIL": ["a@b.com", "not-an-email", "e@f.com", "g@h.com"],
        }
    )
    report = evaluate_schema_compliance(dirty, schema, _sample_config())
    assert report["total_violations"] == 4
    assert report["violations_by_column"]["AMT_INCOME"] == 1
    assert report["violations_by_column"]["CODE_GENDER"] == 2
    assert report["violations_by_column"]["EMAIL"] == 1
    assert 0.0 <= report["compliance_ratio"] < 1.0


def test_quality_scoring_improves_after_cleaning():
    cfg = _sample_config()
    raw = pd.DataFrame(
        {
            "DAYS_EMPLOYED": [-1000.0, -2000.0, 365243.0, np.nan, -1000.0],
            "CODE_GENDER": ["F", "M", "XNA", "F", "F"],
        }
    )
    cleaned = pd.DataFrame(
        {
            "DAYS_EMPLOYED": [-1000.0, -2000.0, -1500.0, -1500.0],
            "CODE_GENDER": ["F", "M", "F", "F"],
        }
    )

    single = compute_quality_score(raw, cfg)
    assert 0.0 <= single["overall_score"] <= 100.0

    comparison = compare_quality_scores(raw, cleaned, cfg)
    assert comparison["score_after"] > comparison["score_before"]
    assert comparison["quality_delta"] > 0
