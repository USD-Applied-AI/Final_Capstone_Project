"""Configuration loading/saving for ClinReady."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
SCHEMA_PATH = CONFIG_DIR / "clinical_schema.yaml"
DATA_DIR = ROOT / "data"

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_settings(path: Path | None = None) -> dict:
    """Return the settings dict. Paths inside are resolved relative to the project root."""
    return _read_yaml(path or SETTINGS_PATH)


def save_settings(settings: dict, path: Path | None = None) -> None:
    """Write the settings dict back to config/settings.yaml."""
    with open(path or SETTINGS_PATH, "w", encoding="utf-8") as fh:
        yaml.safe_dump(settings, fh, sort_keys=False, allow_unicode=True)


def load_schema(path: Path | None = None) -> dict:
    """Load the clinical metadata schema and expected sections."""
    return _read_yaml(path or SCHEMA_PATH)


def resolve_path(p: str) -> Path:
    """Resolve a path relative to the project root (absolute paths are returned unchanged)."""
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def get(settings: dict, dotted: str, default: Any = None) -> Any:
    """Read a nested setting with a dotted key, e.g. get(s, 'scoring.approve_threshold', 75)."""
    cur: Any = settings
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def snapshot(settings: dict) -> dict:
    """A copy of the settings safe to persist with a run (no secrets live in settings)."""
    return copy.deepcopy(settings)


def api_key_for(settings: dict, provider: str) -> str | None:
    """Return the API key of a provider from the environment (None if not configured)."""
    env_name = get(settings, f"llm.providers.{provider}.api_key_env", "")
    if not env_name:
        return None
    return os.environ.get(env_name)
