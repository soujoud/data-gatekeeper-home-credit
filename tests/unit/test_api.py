import json

import numpy as np
import pandas as pd
import pytest
import yaml

from gatekeeper.profiler.api import (
    profile_dataframe,
    profile_file,
    read_dataset,
    write_report,
)

PLOTS = {"missing_heatmap", "outlier_distribution", "correlation_heatmap"}


def _frame(n=120):
    rng = np.random.default_rng(0)
    a = rng.normal(100, 15, n)
    a[:15] = 900
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(n),
            "a": a,
            "b": a * 2 + rng.normal(0, 5, n),
            "c": rng.normal(0, 1, n),
            "kind": rng.choice(["x", "y"], n),
            "SPARSE": [None if i % 3 else float(i) for i in range(n)],
        }
    )


def _csv(tmp_path, name="mini_train.csv"):
    path = tmp_path / name
    _frame().to_csv(path, index=False)
    return path


def _config(tmp_path, **profiler):
    config = {
        "project": {},
        "paths": {"profiling_report": str(tmp_path / "custom" / "p.json")},
        "profiler": profiler,
        "cleaner": {},
        "validator": {},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_write_report_creates_folders_and_valid_json(tmp_path):
    report = {"a": 1, "b": [None, 0.5], "name": "caf\u00e9"}
    target = write_report(report, tmp_path / "nested" / "report.json")
    text = target.read_text(encoding="utf-8")
    assert json.loads(text) == report
    assert text.endswith("\n")


def test_write_report_rejects_nan(tmp_path):
    target = tmp_path / "report.json"
    with pytest.raises(ValueError, match="Out of range"):
        write_report({"x": float("nan")}, target)
    assert not target.exists()


def test_profile_dataframe_without_plots_has_no_artifacts():
    report = profile_dataframe(_frame(), dataset_name="frame")
    assert "artifacts" not in report
    assert report["dataset"]["name"] == "frame"
    assert report["findings"] is not None


def test_profile_dataframe_adds_artifacts_relative_to_the_report(tmp_path):
    report_path = tmp_path / "out" / "report.json"
    report = profile_dataframe(
        _frame(), plots_dir=tmp_path / "out" / "plots", report_path=report_path
    )
    assert set(report["artifacts"]) == PLOTS
    for relative in report["artifacts"].values():
        assert not relative.startswith("/")
        assert (report_path.parent / relative).is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_profile_dataframe_does_not_modify_the_input(tmp_path):
    df = _frame()
    before = df.copy()
    profile_dataframe(df, plots_dir=tmp_path / "plots")
    pd.testing.assert_frame_equal(df, before)


def test_profile_file_writes_the_report_and_plots_next_to_it(tmp_path):
    out = tmp_path / "out" / "profiling_report.json"
    report = profile_file(_csv(tmp_path), out)
    assert report["dataset"]["name"] == "mini_train"
    assert report["dataset"]["n_rows"] == 120
    assert (tmp_path / "out" / "plots" / "missing_heatmap.png").is_file()
    assert report["artifacts"]["missing_heatmap"] == "plots/missing_heatmap.png"


def test_profile_file_without_plots(tmp_path):
    out = tmp_path / "out" / "report.json"
    report = profile_file(_csv(tmp_path), out, make_plots=False)
    assert "artifacts" not in report
    assert not (tmp_path / "out" / "plots").exists()


def test_profile_file_takes_settings_and_output_from_the_config(tmp_path):
    config_path = _config(tmp_path, missing_threshold_warning=0.5)
    report = profile_file(_csv(tmp_path), config_path=config_path, make_plots=False)
    assert (tmp_path / "custom" / "p.json").is_file()
    assert report["missing"]["threshold"] == 0.5


def test_profile_file_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input dataset"):
        profile_file(tmp_path / "nope.csv", tmp_path / "out.json")


def test_unsupported_file_type(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_dataset(path)
