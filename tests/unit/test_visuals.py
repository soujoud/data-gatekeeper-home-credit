from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gatekeeper.profiler.engine import build_profile
from gatekeeper.profiler.visuals import generate_plots, select_outlier_columns

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PLOTS = {"missing_heatmap", "outlier_distribution", "correlation_heatmap"}


def _is_png(path):
    data = path.read_bytes()
    return data[:8] == PNG_SIGNATURE and len(data) > 1_000


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    a = rng.normal(100, 15, n)
    a[:20] = 900  # outliers
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(n),
            "a": a,
            "b": a * 2 + rng.normal(0, 5, n),
            "c": rng.normal(0, 1, n),
            "SPARSE": [None if i % 3 else rng.normal() for i in range(n)],
            "kind": rng.choice(["x", "y", "z"], n),
            "constant_col": ["A"] * n,
        }
    )


def _plot(df, tmp_path):
    report = build_profile(df)
    return generate_plots(df, report, tmp_path / "plots")


def test_generate_plots_writes_three_png_files(df, tmp_path):
    artifacts = _plot(df, tmp_path)
    assert set(artifacts) == PLOTS
    for path in artifacts.values():
        assert _is_png(Path(path))


def test_returned_paths_are_posix_strings_inside_the_output_dir(df, tmp_path):
    artifacts = _plot(df, tmp_path)
    folder = (tmp_path / "plots").as_posix()
    assert all(isinstance(p, str) and p.startswith(folder) for p in artifacts.values())


def test_dataset_without_gaps_still_gets_a_missing_plot(tmp_path):
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 7.0]})
    artifacts = _plot(data, tmp_path)
    assert "missing_heatmap" in artifacts


def test_dataset_without_numeric_columns_skips_numeric_plots(tmp_path):
    data = pd.DataFrame({"kind": ["x", "y", "x", "z"], "other": ["a", "b", "c", "d"]})
    assert set(_plot(data, tmp_path)) == {"missing_heatmap"}


def test_empty_dataframe(tmp_path):
    assert set(_plot(pd.DataFrame(), tmp_path)) == {"missing_heatmap"}


def test_dataframe_is_not_modified(df, tmp_path):
    before = df.copy()
    _plot(df, tmp_path)
    pd.testing.assert_frame_equal(df, before)


def test_wide_dataset_is_limited_and_still_plotted(tmp_path):
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(rng.normal(size=(150, 120)), columns=[f"c{i}" for i in range(120)])
    wide = wide.mask(rng.random(wide.shape) < 0.2)
    assert set(_plot(wide, tmp_path)) == PLOTS


def test_outlier_selection_skips_near_duplicate_columns():
    rng = np.random.default_rng(2)
    n = 300
    a = rng.normal(0, 1, n)
    a[:60] = 40
    b = rng.normal(0, 1, n)
    b[100:130] = 40
    data = pd.DataFrame({"a": a, "a_copy": a * 3 + rng.normal(0, 0.01, n), "b": b})
    report = build_profile(data)
    names = [list(report["columns"])[p] for p in select_outlier_columns(data, report)]
    assert len({"a", "a_copy"} & set(names)) == 1
    assert "b" in names
