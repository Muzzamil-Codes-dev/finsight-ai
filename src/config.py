"""Configuration loader for FinSight AI.

Reads config/config.yaml once and exposes it as a nested object with
dot access, so the rest of the codebase can write `cfg.data.tickers`
instead of `cfg["data"]["tickers"]`.

Usage:
    from src.config import load_config, absolute_path

    cfg = load_config()
    print(cfg.data.tickers)            # ['AAPL', 'MSFT', ...]
    raw_dir = absolute_path(cfg.data.raw_dir)
"""

from pathlib import Path

import yaml

# Project root = one level above src/, regardless of where scripts run from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class ConfigNode:
    """Wraps a nested dict so its keys are reachable with dot notation."""

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                value = ConfigNode(value)
            setattr(self, key, value)

    def __repr__(self) -> str:
        return f"ConfigNode({self.__dict__})"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ConfigNode:
    """Load the YAML config file and return it as a dot-accessible object."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ConfigNode(raw)


def absolute_path(relative: str) -> Path:
    """Resolve a config path like 'data/raw' against the project root.

    Creates the directory if it does not exist, so callers can write to
    it immediately without boilerplate checks.
    """
    path = PROJECT_ROOT / relative
    path.mkdir(parents=True, exist_ok=True)
    return path
