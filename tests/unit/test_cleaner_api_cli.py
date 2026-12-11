"""End-to-end tests for Module 2 Cleaning API, JSON contract, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pandas as pd

from gatekeeper.cleaner import clean_dataframe, clean_file
from gatekeeper.cli import main
from gatekeeper.profiler.api import profile_dataframe
from gatekeeper.utils.config_loader import load_config

SCHEMA_PATH = Path("docs/modules/cleaning_log.schema.json")


def _sample_dirty_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": [101, 102, 103, 103],
            "CODE_GENDER": ["f", "XNA", "m", "m"],
            "AMT_INCOME_TOTAL": [120000.0, None, 180000.0, 180000.0],
            "AMT_CREDIT": [360000.0, 450000.0, 540000.0, 540000.0],
            "AMT_ANNUITY": [18000.0, 22500.0, 27000.0, 27000.0],
            "DAYS_BIRTH": [-12000, -15000, -18000, -18000],
            "DAYS_EMPLOYED": [-1500, 365243, -2400, -2400],
            "CLIENT_EMAIL": [
                "ALICE@EXAMPLE.COM",
                "bob@example.com",
                "carol@example.com",
                "carol@example.com",
            ],
            "APPLICATION_DATE": ["2026/01/05", "2026-01-06", "2026-01-07", "2026-01-07"],
        }
    )


def test_clean_dataframe_improves_quality_and_matches_schema() -> None:
    cfg = load_config()
    raw_df = _sample_dirty_df()
    raw_snapshot = raw_df.copy(deep=True)
    profiling_report = profile_dataframe(raw_df, cfg)

    cleaned_df, log = clean_dataframe(raw_df, cfg, profiling_report=profiling_report)

    pd.testing.assert_frame_equal(raw_df, raw_snapshot)

    assert len(cleaned_df) == 3
    assert cleaned_df["DAYS_EMPLOYED"].max() < 0
    assert "XNA" not in set(cleaned_df["CODE_GENDER"].astype(str))
    assert "AGE_YEARS" in cleaned_df.columns
    assert "CREDIT_INCOME_RATIO" in cleaned_df.columns
    assert log["summary"]["score_after"] > log["summary"]["score_before"]

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=log, schema=schema)


def test_clean_file_and_cli(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw_sample.csv"
    _sample_dirty_df().to_csv(raw_csv, index=False)
    out_csv = tmp_path / "cleaned_data.csv"
    out_log = tmp_path / "cleaning_log.json"

    df_out, log_out = clean_file(raw_csv, out_csv, out_log)
    assert out_csv.is_file()
    assert out_log.is_file()
    assert len(df_out) == len(pd.read_csv(out_csv))
    assert log_out["module"] == "gatekeeper.cleaner"

    cli_csv = tmp_path / "cli_cleaned.csv"
    cli_log = tmp_path / "cli_log.json"
    exit_code = main(
        [
            "clean",
            "--input",
            str(raw_csv),
            "--output-data",
            str(cli_csv),
            "--output-log",
            str(cli_log),
            "--no-fuzzy",
        ]
    )
    assert exit_code == 0
    assert cli_csv.is_file()
    assert cli_log.is_file()

    missing_code = main(["clean", "--input", str(tmp_path / "does_not_exist.csv")])
    assert missing_code == 1
