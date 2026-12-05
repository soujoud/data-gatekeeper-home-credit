from pathlib import Path

import yaml


def test_repository_structure() -> None:
    assert Path("config/pipeline.yaml").exists()
    assert Path("src/gatekeeper").is_dir()


def test_pipeline_config_valid() -> None:
    with open("config/pipeline.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "profiler" in cfg
    assert "cleaner" in cfg
    assert "validator" in cfg
