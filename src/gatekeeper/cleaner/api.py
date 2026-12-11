"""Public Cleaning API orchestrating Module 2 end-to-end."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from gatekeeper.cleaner.cleaning import (
    normalize_columns,
    remove_duplicates,
    replace_sentinels,
)
from gatekeeper.cleaner.imputation import impute_missing_values
from gatekeeper.cleaner.schema import infer_cleaning_schema
from gatekeeper.cleaner.scoring import compare_quality_scores
from gatekeeper.cleaner.transform import transform_features
from gatekeeper.utils.config_loader import load_config
from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict JSON compliance."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        return _sanitize_for_json(obj.item())
    return obj


def clean_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    profiling_report: dict[str, Any] | None = None,
    fuzzy_dedup: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full Module 2 cleaning pipeline on a DataFrame without mutating it."""
    cfg = config or {}
    schema = infer_cleaning_schema(df, cfg, profiling_report=profiling_report)

    step1_df, sentinel_log = replace_sentinels(df, cfg)
    step2_df, norm_log = normalize_columns(step1_df, schema)
    step3_df, dedup_log = remove_duplicates(step2_df, cfg, fuzzy=fuzzy_dedup)
    step4_df, impute_log = impute_missing_values(step3_df, cfg, schema=schema)

    quality = compare_quality_scores(df, step4_df, cfg, schema=schema)
    cleaned_df, transform_log = transform_features(step4_df, cfg)

    cleaning_log: dict[str, Any] = {
        "module": "gatekeeper.cleaner",
        "summary": {
            "rows_before": len(df),
            "rows_after": len(cleaned_df),
            "columns_before": df.shape[1],
            "columns_after": cleaned_df.shape[1],
            "score_before": quality["score_before"],
            "score_after": quality["score_after"],
            "quality_delta": quality["quality_delta"],
        },
        "quality": quality,
        "steps": [
            sentinel_log,
            norm_log,
            dedup_log,
            impute_log,
            transform_log,
        ],
    }
    return cleaned_df, _sanitize_for_json(cleaning_log)


def write_cleaning_outputs(
    cleaned_df: pd.DataFrame,
    cleaning_log: dict[str, Any],
    output_data_path: str | Path,
    output_log_path: str | Path,
) -> tuple[Path, Path]:
    """Write cleaned_data.csv and strict deterministic cleaning_log.json."""
    data_path = Path(output_data_path)
    log_path = Path(output_log_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(data_path, index=False)
    serialized = json.dumps(_sanitize_for_json(cleaning_log), indent=2, allow_nan=False)
    log_path.write_text(serialized + "\n", encoding="utf-8")
    return data_path, log_path


def clean_file(
    input_path: str | Path,
    output_data_path: str | Path | None = None,
    output_log_path: str | Path | None = None,
    config_path: str | Path | None = None,
    *,
    profiling_report_path: str | Path | None = None,
    fuzzy_dedup: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read raw CSV (read-only), clean it, and write cleaned_data.csv + cleaning_log.json."""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input CSV file not found: {src}")

    cfg = load_config(config_path) if config_path is not None else load_config()
    paths_cfg = cfg.get("paths", {}) or {}

    resolved_data_out = Path(
        output_data_path or paths_cfg.get("cleaned_data", "results/cleaned_data.csv")
    )
    resolved_log_out = Path(
        output_log_path or paths_cfg.get("cleaning_log", "results/cleaning_log.json")
    )

    profiling_report: dict[str, Any] | None = None
    if profiling_report_path is not None:
        rep_path = Path(profiling_report_path)
        if not rep_path.exists():
            raise FileNotFoundError(f"Profiling report not found: {rep_path}")
        profiling_report = json.loads(rep_path.read_text(encoding="utf-8"))

    logger.info("Reading raw dataset from %s", src)
    raw_df = pd.read_csv(src, low_memory=False)
    cleaned_df, cleaning_log = clean_dataframe(
        raw_df,
        cfg,
        profiling_report=profiling_report,
        fuzzy_dedup=fuzzy_dedup,
    )
    write_cleaning_outputs(cleaned_df, cleaning_log, resolved_data_out, resolved_log_out)
    logger.info(
        "Wrote cleaned dataset (%d rows) to %s and log to %s",
        len(cleaned_df),
        resolved_data_out,
        resolved_log_out,
    )
    return cleaned_df, cleaning_log
