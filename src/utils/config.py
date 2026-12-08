"""Configuration loading for ChurnIQ.

Loads YAML config and exposes a small accessor API. Environment variables
override selected values (e.g. DATABASE_URL).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=1)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache the YAML configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    # Environment overrides
    db_url = os.environ.get("DATABASE_URL")
    if db_url:
        config.setdefault("database", {})["default_url"] = db_url
    return config


def get_config() -> dict[str, Any]:
    return load_config()
