"""Centralised configuration loader.

Resolves every path declared in ``config/config.yaml`` to an absolute path
anchored at the project root so the pipeline can be launched from anywhere
(scripts, notebooks, or ``python -m`` module invocations).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

# Top-level sections whose values are repo-relative paths to be absolutised.
_PATH_SECTIONS = ("raw_files", "paths")


def _absolutise(cfg: Dict[str, Any]) -> Dict[str, Any]:
    for section in _PATH_SECTIONS:
        if isinstance(cfg.get(section), dict):
            cfg[section] = {k: str(PROJECT_ROOT / v) for k, v in cfg[section].items()}
    return cfg


@lru_cache(maxsize=1)
def get_config(path: str | Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load the YAML config once and cache it with absolute paths."""
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)
    cfg["project_root"] = str(PROJECT_ROOT)
    return _absolutise(cfg)


def ensure_dirs() -> None:
    """Create every directory the pipeline writes to."""
    cfg = get_config()
    file_keys = ("interim", "processed", "train", "valid", "test", "metrics", "iv_report")
    for key in file_keys:
        Path(cfg["paths"][key]).parent.mkdir(parents=True, exist_ok=True)
    for key in ("model_dir", "figures", "tableau"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":  # pragma: no cover - debugging helper
    import json

    print(json.dumps(get_config(), indent=2))
