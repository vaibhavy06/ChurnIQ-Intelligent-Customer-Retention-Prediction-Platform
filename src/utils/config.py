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

# Load .env then .env.local (Neon CLI writes connection strings to
# .env.local). Existing env vars take precedence.
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env.local", override=False)


@lru_cache(maxsize=1)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache the YAML configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    # Environment overrides
    db_url = os.environ.get("DATABASE_URL")
    # python-dotenv-loaded values live in os.environ too; ensure a driver
    # scheme exists for Neon-style bare postgresql:// URLs.
    local_url = None
    env_local = PROJECT_ROOT / ".env.local"
    if env_local.exists():
        for line in env_local.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                local_url = line.split("=", 1)[1].strip().strip('"').strip("'")
    effective = db_url or local_url
    if effective and effective.startswith("postgresql://"):
        effective = effective.replace("postgresql://",
                                      "postgresql+psycopg2://", 1)
        os.environ["DATABASE_URL"] = effective
    if effective:
        config.setdefault("database", {})["default_url"] = effective
    return config


def get_config() -> dict[str, Any]:
    return load_config()
