from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "pipeline.yaml"
REQUIRED_SECTIONS = ("project", "paths", "profiler", "cleaner", "validator")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML pipeline configuration and check its required sections.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: invalid YAML, not a mapping, or required sections missing.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError(  # noqa: TRY004 (ValueError is the documented error)
            f"Configuration in {path} must be a YAML mapping"
        )

    missing = [s for s in REQUIRED_SECTIONS if s not in config]
    if missing:
        raise ValueError(f"Missing required config sections in {path}: {missing}")

    return config
