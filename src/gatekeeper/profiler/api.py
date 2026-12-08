"""Public API of Module 1: profile a dataset, then write the report and plots."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from gatekeeper.profiler.engine import build_profile
from gatekeeper.profiler.visuals import generate_plots
from gatekeeper.utils.config_loader import load_config
from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REPORT_PATH = "results/profiling_report.json"
SUPPORTED_EXTENSIONS = (".csv",)


def _check_source(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type {path.suffix!r}: expected a CSV file")


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV dataset. The file is never modified."""
    source = Path(path)
    _check_source(source)
    return pd.read_csv(source, low_memory=False)


def write_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write ``report`` as strict, human-readable JSON and return the file path.

    Raises:
        ValueError: the report contains NaN or infinity (invalid JSON).
    """
    target = Path(output_path)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n", encoding="utf-8")
    logger.info("Saved profiling report to %s", target)
    return target


def _relative_to(path: str | Path, start: Path) -> str:
    """Path of a plot relative to the report folder, so the report is portable."""
    try:
        return Path(os.path.relpath(Path(path).resolve(), start)).as_posix()
    except ValueError:  # different drives on Windows
        return Path(path).as_posix()


def profile_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    dataset_name: str | None = None,
    sample_size: int = 10_000,
    plots_dir: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Profile an in-memory DataFrame (never modified).

    Args:
        df: dataset to profile.
        config: pipeline configuration (the ``profiler`` section is used).
        dataset_name: name stored in ``dataset.name``.
        sample_size: values inspected per column when inferring types and formats.
        plots_dir: draw the plots into this folder and add an ``artifacts``
            section. ``None`` skips the plots.
        report_path: also write the JSON report there. When given, the paths in
            ``artifacts`` are relative to the report's folder.
    """
    report = build_profile(
        df, config, dataset_name=dataset_name, sample_size=sample_size
    )
    if plots_dir is not None:
        artifacts = generate_plots(df, report, plots_dir)
        if report_path is not None:
            start = Path(report_path).resolve().parent
            artifacts = {key: _relative_to(path, start) for key, path in artifacts.items()}
        report["artifacts"] = artifacts
    if report_path is not None:
        write_report(report, report_path)
    return report


def profile_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config_path: str | Path | None = None,
    *,
    plots_dir: str | Path | None = None,
    make_plots: bool = True,
    sample_size: int = 10_000,
) -> dict[str, Any]:
    """Profile a CSV file, then write ``profiling_report.json`` and the plots.

    Args:
        input_path: CSV file to profile.
        output_path: report path. Defaults to ``paths.profiling_report`` from the
            configuration, then to ``results/profiling_report.json``.
        config_path: pipeline YAML. Defaults to ``config/pipeline.yaml`` at the
            repository root.
        plots_dir: folder of the plots. Defaults to ``plots/`` next to the report.
        make_plots: set to False to skip the plots (faster on large files).
        sample_size: values inspected per column when inferring types and formats.

    Raises:
        FileNotFoundError: the input or the configuration file is missing.
        ValueError: unsupported file type, invalid configuration or unreadable CSV.
    """
    source = Path(input_path)
    _check_source(source)
    config = load_config(config_path)
    if output_path is None:
        output_path = (config.get("paths") or {}).get("profiling_report", DEFAULT_REPORT_PATH)
    report_path = Path(output_path)
    plots = None
    if make_plots:
        plots = Path(plots_dir) if plots_dir is not None else report_path.parent / "plots"
    logger.info("Loading dataset from %s", source)
    df = read_dataset(source)
    return profile_dataframe(
        df,
        config,
        dataset_name=source.stem,
        sample_size=sample_size,
        plots_dir=plots,
        report_path=report_path,
    )
