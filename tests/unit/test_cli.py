import json

import numpy as np
import pandas as pd
import pytest

from gatekeeper.cli import main


def _csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    a = rng.normal(0, 1, n)
    path = tmp_path / "mini_train.csv"
    pd.DataFrame(
        {"SK_ID_CURR": range(n), "a": a, "b": a * 2 + rng.normal(0, 0.1, n),
         "CODE_GENDER": rng.choice(["M", "F"], n)}
    ).to_csv(path, index=False)
    return path


def test_cli_profile_without_plots(tmp_path):
    out = tmp_path / "out" / "profiling_report.json"
    code = main(["profile", "-i", str(_csv(tmp_path)), "-o", str(out), "--no-plots"])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["dataset"] == {"name": "mini_train", "n_rows": 60, "n_columns": 4}
    assert "artifacts" not in payload


def test_cli_profile_with_plots(tmp_path):
    out = tmp_path / "out" / "profiling_report.json"
    code = main(["profile", "-i", str(_csv(tmp_path)), "-o", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "missing_heatmap" in payload["artifacts"]
    assert (tmp_path / "out" / "plots" / "missing_heatmap.png").is_file()


def test_cli_custom_plots_dir(tmp_path):
    out = tmp_path / "report.json"
    plots = tmp_path / "figures"
    code = main(["profile", "-i", str(_csv(tmp_path)), "-o", str(out),
                 "--plots-dir", str(plots)])
    assert code == 0
    assert (plots / "missing_heatmap.png").is_file()


def test_cli_missing_input_returns_1(tmp_path):
    assert main(["profile", "--input", str(tmp_path / "nope.csv")]) == 1


def test_cli_invalid_config_returns_1(tmp_path):
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("- not\n- a mapping\n", encoding="utf-8")
    code = main(["profile", "-i", str(_csv(tmp_path)), "-o", str(tmp_path / "o.json"),
                 "-c", str(bad_config), "--no-plots"])
    assert code == 1


def test_cli_requires_a_command():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_cli_rejects_a_non_positive_sample_size(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["profile", "-i", str(_csv(tmp_path)), "--sample-size", "0"])
    assert exc.value.code == 2
