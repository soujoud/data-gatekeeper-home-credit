import pytest
import yaml

from gatekeeper.utils.config_loader import REQUIRED_SECTIONS, load_config


def _write_yaml(tmp_path, data):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_config_success(tmp_path):
    path = _write_yaml(tmp_path, {s: {} for s in REQUIRED_SECTIONS})
    assert set(REQUIRED_SECTIONS) <= set(load_config(path))


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_load_config_not_a_mapping(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_load_config_missing_sections(tmp_path):
    path = _write_yaml(tmp_path, {"project": {}})
    with pytest.raises(ValueError, match="profiler"):
        load_config(path)


def test_default_project_config_is_valid():
    assert "profiler" in load_config()
