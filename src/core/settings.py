from __future__ import annotations

import configparser
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.core.paths import PROJECT_ROOT


class ConfigurationError(ValueError):
    """Raised when configuration values or credentials are missing or invalid."""


VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "all",
        "world",
        "asia",
        "africa",
        "europe",
        "south_america",
        "north_america",
        "oceania",
    }
)
VALID_DEVICES: frozenset[str] = frozenset({"cpu", "gpu", "modal", "modal_auto", "kaggle_auto"})
VALID_MODAL_GPUS: frozenset[str] = frozenset({"T4", "L4", "A10G", "A100"})
VALID_MODELS: frozenset[str] = frozenset({"roberta", "distilbert"})
VALID_COMPRESSIONS: frozenset[str] = frozenset({"zstd", "snappy", "gzip", "none"})

MODEL_REGISTRY: dict[str, str] = {
    "roberta": "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
    "distilbert": "tabularisai/multilingual-sentiment-analysis",
}

_REDDIT_PLACEHOLDERS: tuple[str, ...] = (
    "your_reddit_",
    "YOUR_CLIENT_",
    "YOUR_SECRET_",
    "YourApp:",
)
_KAGGLE_PLACEHOLDERS: tuple[str, ...] = (
    "KGAT_your_",
    "your_kaggle_",
)
_MODAL_PLACEHOLDERS: tuple[str, ...] = (
    "ak-your_",
    "as-your_",
    "your_modal_",
)


def _is_placeholder(value: str, prefixes: tuple[str, ...]) -> bool:
    return any(value.startswith(prefix) for prefix in prefixes)


def _clean_env_value(raw: str | None) -> str:
    val = (raw or "").strip().strip("\r\n")
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    return val


def _lookup_env(source: Mapping[str, str], *names: str) -> str:
    """Look up env keys tolerant of Windows UTF-8 BOM, CRLF endings, and surrounding quotes."""
    for name in names:
        if name in source:
            cleaned = _clean_env_value(source.get(name))
            if cleaned:
                return cleaned

    target_set = set(names)
    for raw_key, raw_val in source.items():
        if raw_key.lstrip("\ufeff").strip() in target_set:
            cleaned = _clean_env_value(raw_val)
            if cleaned:
                return cleaned

    return ""


@dataclass(frozen=True)
class RedditCredentials:
    """Validated Reddit API credentials loaded from environment variables."""

    client_id: str
    client_secret: str
    user_agent: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RedditCredentials:
        source = os.environ if env is None else env
        client_id = _lookup_env(source, "REDDIT_CLIENT_ID", "CLIENT_ID")
        client_secret = _lookup_env(source, "REDDIT_CLIENT_SECRET", "CLIENT_SECRET")
        user_agent = _lookup_env(source, "REDDIT_USER_AGENT", "USER_AGENT")

        missing: list[str] = []
        if not client_id or _is_placeholder(client_id, _REDDIT_PLACEHOLDERS):
            missing.append("REDDIT_CLIENT_ID")
        if not client_secret or _is_placeholder(client_secret, _REDDIT_PLACEHOLDERS):
            missing.append("REDDIT_CLIENT_SECRET")
        if not user_agent or _is_placeholder(user_agent, _REDDIT_PLACEHOLDERS):
            missing.append("REDDIT_USER_AGENT")

        if missing:
            raise ConfigurationError(
                f"Missing or placeholder Reddit credentials: {', '.join(missing)}"
            )

        return cls(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )


@dataclass(frozen=True)
class KaggleCredentials:
    """Kaggle API credentials supporting modern KGAT_ token and legacy username/key."""

    api_token: str | None = None
    username: str | None = None
    legacy_key: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> KaggleCredentials:
        source = os.environ if env is None else env

        raw_token = _lookup_env(source, "KAGGLE_API_TOKEN")
        api_token = (
            None
            if not raw_token or _is_placeholder(raw_token, _KAGGLE_PLACEHOLDERS)
            else raw_token
        )

        raw_username = _lookup_env(source, "KAGGLE_USERNAME")
        username = (
            None
            if not raw_username or _is_placeholder(raw_username, _KAGGLE_PLACEHOLDERS)
            else raw_username
        )

        raw_key = _lookup_env(source, "KAGGLE_KEY")
        legacy_key = (
            None
            if not raw_key or _is_placeholder(raw_key, _KAGGLE_PLACEHOLDERS)
            else raw_key
        )

        return cls(api_token=api_token, username=username, legacy_key=legacy_key)

    def validate(self) -> None:
        """Raise ConfigurationError if no usable Kaggle authentication is present."""
        if self.api_token:
            return
        if self.username and self.legacy_key:
            return
        raise ConfigurationError(
            "Missing Kaggle credentials. Set KAGGLE_API_TOKEN (KGAT_...) "
            "or both KAGGLE_USERNAME and KAGGLE_KEY."
        )


@dataclass(frozen=True)
class ModalCredentials:
    """Modal serverless GPU API token credentials loaded from environment variables."""

    token_id: str | None = None
    token_secret: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ModalCredentials:
        source = os.environ if env is None else env

        raw_id = _lookup_env(source, "MODAL_TOKEN_ID")
        token_id = (
            None
            if not raw_id or _is_placeholder(raw_id, _MODAL_PLACEHOLDERS)
            else raw_id
        )

        raw_secret = _lookup_env(source, "MODAL_TOKEN_SECRET")
        token_secret = (
            None
            if not raw_secret or _is_placeholder(raw_secret, _MODAL_PLACEHOLDERS)
            else raw_secret
        )

        return cls(token_id=token_id, token_secret=token_secret)

    def validate(self) -> None:
        """Raise ConfigurationError if Modal token ID or secret is missing."""
        if self.token_id and self.token_secret:
            return
        raise ConfigurationError(
            "Missing Modal credentials. Set MODAL_TOKEN_ID (ak-...) "
            "and MODAL_TOKEN_SECRET (as-...) in .env."
        )


@dataclass(frozen=True)
class Settings:
    """Typed and validated pipeline settings loaded from config/config.ini."""

    category: str = "europe"
    comment_max_days: int = 7
    data_dir: str = "data"
    parquet_compression: str = "zstd"
    subreddit_cache_ttl_days: int = 7
    comment_approve_point: int = 1000
    sub_approve_point: int = 100000
    post_limit: int = 150
    post_comment_approve_limit: int = 50
    comment_link_limit: int = 32
    checkpoint_batch_size: int = 10
    max_retries: int = 4
    retry_base_seconds: float = 5.0
    device_type: str = "modal_auto"
    cpu_cores: int = 4
    model_name: str = "roberta"
    min_comment_length: int = 10
    kaggle_dataset_name: str = "reddit-sentiment-data"
    kaggle_min_rows_fallback_cpu: int = 100
    kaggle_poll_interval_seconds: int = 30
    kaggle_timeout_minutes: int = 45
    modal_app_name: str = "reddit-sentinel-scorer"
    modal_gpu: str = "T4"
    modal_batch_size: int = 128
    modal_min_rows_fallback_cpu: int = 100
    modal_max_delta_rows_per_run: int = 60000
    modal_timeout_seconds: int = 600

    def __post_init__(self) -> None:
        object.__setattr__(self, "modal_gpu", self.modal_gpu.strip().upper())
        if self.category not in VALID_CATEGORIES:
            raise ConfigurationError(
                f"Invalid category '{self.category}'. Must be one of {sorted(VALID_CATEGORIES)}."
            )
        if self.device_type not in VALID_DEVICES:
            raise ConfigurationError(
                f"Invalid device_type '{self.device_type}'. "
                f"Must be one of {sorted(VALID_DEVICES)}."
            )
        if self.model_name not in VALID_MODELS:
            raise ConfigurationError(
                f"Invalid model_name '{self.model_name}'. Must be one of {sorted(VALID_MODELS)}."
            )
        if self.parquet_compression not in VALID_COMPRESSIONS:
            raise ConfigurationError(
                f"Invalid parquet_compression '{self.parquet_compression}'. "
                f"Must be one of {sorted(VALID_COMPRESSIONS)}."
            )
        if self.comment_max_days < 1:
            raise ConfigurationError("comment_max_days must be >= 1.")
        if self.subreddit_cache_ttl_days < 0:
            raise ConfigurationError("subreddit_cache_ttl_days must be >= 0.")
        if self.comment_approve_point < 0:
            raise ConfigurationError("comment_approve_point must be >= 0.")
        if self.sub_approve_point < 0:
            raise ConfigurationError("sub_approve_point must be >= 0.")
        if self.post_limit < 1:
            raise ConfigurationError("post_limit must be >= 1.")
        if self.post_comment_approve_limit < 0:
            raise ConfigurationError("post_comment_approve_limit must be >= 0.")
        if self.comment_link_limit < -1:
            raise ConfigurationError("comment_link_limit must be >= -1 (-1 means expand all).")
        if self.checkpoint_batch_size < 1:
            raise ConfigurationError("checkpoint_batch_size must be >= 1.")
        if self.max_retries < 0:
            raise ConfigurationError("max_retries must be >= 0.")
        if self.retry_base_seconds <= 0:
            raise ConfigurationError("retry_base_seconds must be > 0.")
        if self.cpu_cores < 1:
            raise ConfigurationError("cpu_cores must be >= 1.")
        if self.min_comment_length < 1:
            raise ConfigurationError("min_comment_length must be >= 1.")
        if not self.kaggle_dataset_name.strip():
            raise ConfigurationError("kaggle.dataset_name must not be empty.")
        if self.kaggle_min_rows_fallback_cpu < 0:
            raise ConfigurationError("kaggle.min_rows_fallback_cpu must be >= 0.")
        if self.kaggle_poll_interval_seconds < 1:
            raise ConfigurationError("kaggle.poll_interval_seconds must be >= 1.")
        if self.kaggle_timeout_minutes < 1:
            raise ConfigurationError("kaggle.timeout_minutes must be >= 1.")
        if not self.modal_app_name.strip():
            raise ConfigurationError("modal.app_name must not be empty.")
        if self.modal_gpu not in VALID_MODAL_GPUS:
            raise ConfigurationError(
                f"Invalid modal.gpu '{self.modal_gpu}'. "
                f"Must be one of {sorted(VALID_MODAL_GPUS)}."
            )
        if self.modal_batch_size < 1:
            raise ConfigurationError("modal.batch_size must be >= 1.")
        if self.modal_min_rows_fallback_cpu < 0:
            raise ConfigurationError("modal.min_rows_fallback_cpu must be >= 0.")
        if self.modal_max_delta_rows_per_run < 0:
            raise ConfigurationError("modal.max_delta_rows_per_run must be >= 0.")
        if self.modal_timeout_seconds < 30:
            raise ConfigurationError("modal.timeout_seconds must be >= 30.")

    @property
    def praw_replace_more_limit(self) -> int | None:
        return None if self.comment_link_limit == -1 else self.comment_link_limit

    @property
    def hf_model_id(self) -> str:
        return MODEL_REGISTRY[self.model_name]

    @classmethod
    def from_ini(cls, config_path: str | Path | None = None) -> Settings:
        path = (
            Path(config_path)
            if config_path is not None
            else (PROJECT_ROOT / "config" / "config.ini")
        )
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")

        parser = configparser.ConfigParser()
        parser.read(path, encoding="utf-8")

        try:
            return cls(
                category=parser.get("global", "category", fallback="europe").strip().lower(),
                comment_max_days=parser.getint("global", "comment_max_days", fallback=7),
                data_dir=parser.get("storage", "data_dir", fallback="data").strip(),
                parquet_compression=parser.get(
                    "storage", "parquet_compression", fallback="zstd"
                )
                .strip()
                .lower(),
                subreddit_cache_ttl_days=parser.getint(
                    "storage", "subreddit_cache_ttl_days", fallback=7
                ),
                comment_approve_point=parser.getint(
                    "check_subreddits", "comment_approve_point", fallback=1000
                ),
                sub_approve_point=parser.getint(
                    "check_subreddits", "sub_approve_point", fallback=100000
                ),
                post_limit=parser.getint("reddit_post_scraper", "post_limit", fallback=150),
                post_comment_approve_limit=parser.getint(
                    "reddit_post_scraper", "post_comment_approve_limit", fallback=50
                ),
                comment_link_limit=parser.getint(
                    "reddit_comment_scraper", "comment_link_limit", fallback=32
                ),
                checkpoint_batch_size=parser.getint(
                    "reddit_comment_scraper", "checkpoint_batch_size", fallback=10
                ),
                max_retries=parser.getint("reddit_comment_scraper", "max_retries", fallback=4),
                retry_base_seconds=parser.getfloat(
                    "reddit_comment_scraper", "retry_base_seconds", fallback=5.0
                ),
                device_type=parser.get("analysis", "device_type", fallback="modal_auto")
                .strip()
                .lower(),
                cpu_cores=parser.getint("analysis", "cpu_cores", fallback=4),
                model_name=parser.get("analysis", "model_name", fallback="roberta")
                .strip()
                .lower(),
                min_comment_length=parser.getint("analysis", "min_comment_length", fallback=10),
                kaggle_dataset_name=parser.get(
                    "kaggle", "dataset_name", fallback="reddit-sentiment-data"
                ).strip(),
                kaggle_min_rows_fallback_cpu=parser.getint(
                    "kaggle", "min_rows_fallback_cpu", fallback=100
                ),
                kaggle_poll_interval_seconds=parser.getint(
                    "kaggle", "poll_interval_seconds", fallback=30
                ),
                kaggle_timeout_minutes=parser.getint("kaggle", "timeout_minutes", fallback=45),
                modal_app_name=parser.get(
                    "modal", "app_name", fallback="reddit-sentinel-scorer"
                ).strip(),
                modal_gpu=parser.get("modal", "gpu", fallback="T4").strip().upper(),
                modal_batch_size=parser.getint("modal", "batch_size", fallback=128),
                modal_min_rows_fallback_cpu=parser.getint(
                    "modal", "min_rows_fallback_cpu", fallback=100
                ),
                modal_max_delta_rows_per_run=parser.getint(
                    "modal", "max_delta_rows_per_run", fallback=60000
                ),
                modal_timeout_seconds=parser.getint("modal", "timeout_seconds", fallback=600),
            )
        except ValueError as exc:
            if isinstance(exc, ConfigurationError):
                raise
            raise ConfigurationError(f"Invalid value in {path}: {exc}") from exc
