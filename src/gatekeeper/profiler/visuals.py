"""Diagnostic plots for Module 1.

Three plots are produced from the dataset and its profile: a missing-value
heatmap, an outlier distribution and a correlation heatmap. They are drawn with
matplotlib's object-oriented ``Figure`` API (no pyplot state), so they work on
servers and in CI without a display. Plots contain column names and aggregated
shapes only, never a list of raw values.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from pandas.api import types as ptypes

from gatekeeper.profiler.engine import missing_matrix
from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)

MISSING_MAX_ROWS = 500
MISSING_MAX_COLUMNS = 60
OUTLIER_TOP_COLUMNS = 12
OUTLIER_CANDIDATES = 40
MAX_OUTLIER_CORRELATION = 0.9
OUTLIER_SAMPLE_ROWS = 50_000
CORRELATION_MAX_COLUMNS = 30
ANNOTATE_MAX_COLUMNS = 15
MIN_CORRELATION_COLUMNS = 2
ROBUST_CLIP = 10.0
DPI = 150
NAVY = "#1F3864"
TEAL = "#2A7F9E"
PAPER = "#F4F1EA"
_EXCLUDED_SEMANTICS = ("identifier", "constant", "empty", "mixed")


def _save(fig: Figure, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=DPI, bbox_inches="tight")
    logger.info("Saved plot %s", target)
    return target


def _numeric_positions(
    df: pd.DataFrame, report: dict[str, Any], *, allow_flags: bool
) -> list[int]:
    """Positions of the numeric columns worth plotting."""
    excluded = _EXCLUDED_SEMANTICS if allow_flags else (*_EXCLUDED_SEMANTICS, "binary_flag")
    positions = []
    for position, entry in enumerate(report["columns"].values()):
        series = df.iloc[:, position]
        numeric = ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)
        if numeric and entry["semantic_type"] not in excluded:
            positions.append(position)
    return positions


def plot_missing_heatmap(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Heatmap of missing values (dark = missing) for the most incomplete columns."""
    matrix = missing_matrix(df)
    ratios = matrix.mean() if not matrix.empty else pd.Series(dtype=float)
    columns = ratios[ratios > 0].sort_values(ascending=False).head(MISSING_MAX_COLUMNS)
    fig = Figure(figsize=(max(8.0, 0.25 * len(columns) + 3), 6))
    ax = fig.subplots()
    if columns.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
        ax.set_axis_off()
    else:
        rows = np.linspace(0, len(matrix) - 1, min(len(matrix), MISSING_MAX_ROWS))
        data = matrix.iloc[rows.astype(int)][columns.index].astype(int)
        sns.heatmap(
            data, ax=ax, cbar=False, yticklabels=False, xticklabels=True,
            cmap=ListedColormap([PAPER, NAVY]),
        )
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(
            f"Missing values: top {len(columns)} of {int((ratios > 0).sum())} "
            f"columns with gaps (sample of {len(data)} rows)"
        )
    return _save(fig, output_path)


def select_outlier_columns(
    df: pd.DataFrame,
    report: dict[str, Any],
    top_n: int = OUTLIER_TOP_COLUMNS,
    max_correlation: float = MAX_OUTLIER_CORRELATION,
) -> list[int]:
    """Positions of the columns with the most IQR outliers.

    A column is skipped when it is almost a copy of one already chosen (absolute
    correlation at or above ``max_correlation``), so the plot is not filled with
    near-duplicate columns such as ``*_AVG`` / ``*_MEDI`` / ``*_MODE`` variants.
    """
    entries = list(report["columns"].values())
    ranked = []
    for position in _numeric_positions(df, report, allow_flags=False):
        entry = entries[position]
        stats = entry["stats"]
        if entry["non_null_count"] and stats and (stats["q3"] - stats["q1"]) > 0:
            ranked.append((-stats["n_outliers_iqr"] / entry["non_null_count"], position))
    candidates = [position for _, position in sorted(ranked)[:OUTLIER_CANDIDATES]]
    if len(candidates) < MIN_CORRELATION_COLUMNS:
        return candidates[:top_n]
    sample = df.iloc[:, candidates]
    if len(sample) > OUTLIER_SAMPLE_ROWS:
        sample = sample.sample(n=OUTLIER_SAMPLE_ROWS, random_state=42)
    corr = np.nan_to_num(sample.corr().abs().to_numpy())
    chosen: list[int] = []
    for index in range(len(candidates)):
        if all(corr[index, other] < max_correlation for other in chosen):
            chosen.append(index)
        if len(chosen) == top_n:
            break
    return [candidates[index] for index in chosen]


def plot_outlier_distribution(
    df: pd.DataFrame, report: dict[str, Any], output_path: str | Path
) -> Path | None:
    """Box plots of the columns with the highest share of IQR outliers.

    Values are robust-scaled, ``(x - median) / IQR``, and clipped, so columns
    with very different units can be compared. Near-duplicate columns are
    skipped. Returns None if no column fits.
    """
    positions = select_outlier_columns(df, report)
    if not positions:
        return None
    column_names = list(report["columns"])
    entries = list(report["columns"].values())
    names, arrays = [], []
    for position in positions:
        entry = entries[position]
        values = pd.to_numeric(df.iloc[:, position], errors="coerce").dropna()
        if len(values) > OUTLIER_SAMPLE_ROWS:
            values = values.sample(n=OUTLIER_SAMPLE_ROWS, random_state=42)
        stats = entry["stats"]
        scaled = (values - stats["median"]) / (stats["q3"] - stats["q1"])
        arrays.append(scaled.clip(-ROBUST_CLIP, ROBUST_CLIP).to_numpy())
        names.append(column_names[position])
    fig = Figure(figsize=(max(8.0, 0.8 * len(names) + 2), 6))
    ax = fig.subplots()
    boxes = ax.boxplot(arrays, patch_artist=True, flierprops={"markersize": 2})
    for box in boxes["boxes"]:
        box.set_facecolor(TEAL)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("robust z-score")
    ax.set_title(f"Outlier distribution (robust z-score, clipped at ±{ROBUST_CLIP:g})")
    return _save(fig, output_path)


def plot_correlation_heatmap(
    df: pd.DataFrame, report: dict[str, Any], output_path: str | Path
) -> Path | None:
    """Correlation heatmap of the most correlated numeric columns.

    Returns None when fewer than two numeric columns qualify.
    """
    positions = _numeric_positions(df, report, allow_flags=True)
    if len(positions) < MIN_CORRELATION_COLUMNS:
        return None
    method = report.get("correlations", {}).get("method", "pearson")
    corr = df.iloc[:, positions].corr(method=method)
    n_candidates = len(corr)
    if len(corr) > CORRELATION_MAX_COLUMNS:
        strength = np.nan_to_num(corr.abs().to_numpy())
        np.fill_diagonal(strength, 0)
        best = np.argsort(-strength.max(axis=1), kind="stable")[:CORRELATION_MAX_COLUMNS]
        corr = corr.iloc[sorted(best), sorted(best)]
    fig = Figure(figsize=(10, 8.5))
    ax = fig.subplots()
    sns.heatmap(
        corr, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, square=True,
        annot=len(corr) <= ANNOTATE_MAX_COLUMNS, fmt=".2f", annot_kws={"size": 7},
        xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7},
    )
    ax.tick_params(labelsize=7)
    shown = (
        f"{len(corr)} most correlated of {n_candidates}"
        if len(corr) < n_candidates
        else f"{len(corr)} columns"
    )
    ax.set_title(f"Correlation heatmap ({method}, {shown})")
    return _save(fig, output_path)


def generate_plots(
    df: pd.DataFrame, report: dict[str, Any], output_dir: str | Path
) -> dict[str, str]:
    """Draw every plot into ``output_dir`` and return ``{name: path}``.

    Plots that cannot be drawn for lack of data are skipped. The result is
    meant for the ``artifacts`` section of the profiling report.
    """
    folder = Path(output_dir)
    jobs: tuple[tuple[str, Callable[[Path], Path | None]], ...] = (
        ("missing_heatmap", lambda path: plot_missing_heatmap(df, path)),
        ("outlier_distribution", lambda path: plot_outlier_distribution(df, report, path)),
        ("correlation_heatmap", lambda path: plot_correlation_heatmap(df, report, path)),
    )
    artifacts: dict[str, str] = {}
    for name, draw in jobs:
        result = draw(folder / f"{name}.png")
        if result is None:
            logger.info("Skipped %s: not enough suitable columns", name)
        else:
            artifacts[name] = result.as_posix()
    return artifacts
