from __future__ import annotations

import configparser
from pathlib import Path
from typing import Any

from src.core.paths import PROJECT_ROOT

_config: configparser.ConfigParser | None = None


def reset_config_cache() -> None:
    """Clear the cached ConfigParser instance (useful in tests)."""
    global _config
    _config = None


def load_config(path: str | Path | None = None) -> configparser.ConfigParser:
    global _config
    if _config is None:
        config = configparser.ConfigParser()
        resolved = Path(path) if path is not None else (PROJECT_ROOT / "config" / "config.ini")
        resolved = resolved.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Config not found: {resolved}")

        config.read(resolved, encoding="utf-8")
        _config = config

    return _config


def get_config(
    section: str,
    key: str,
    fallback: Any = None,
    type: type[Any] = str,
    path: str | Path | None = None,
) -> Any:
    config = load_config(path)
    value_type = type
    if value_type is int:
        return config.getint(section, key, fallback=fallback)
    if value_type is bool:
        return config.getboolean(section, key, fallback=fallback)
    if value_type is float:
        return config.getfloat(section, key, fallback=fallback)
    return config.get(section, key, fallback=fallback)
