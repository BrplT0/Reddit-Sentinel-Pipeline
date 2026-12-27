from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.core.paths import PROJECT_ROOT, DataPaths
from src.core.settings import Settings
from src.storage.schemas import (
    GOLD_COUNTRY_DAILY_SCHEMA,
    GOLD_COUNTRY_SNAPSHOT_SCHEMA,
    GOLD_SUBREDDIT_DAILY_SCHEMA,
    empty_dataframe,
)

try:
    import streamlit as _st
except ImportError:  # pragma: no cover
    _st = None


def _cache_data_ttl(ttl: int = 300):
    """Apply Streamlit's cache_data decorator when streamlit is installed."""
    if _st is not None:
        return _st.cache_data(ttl=ttl)

    def _identity(func):
        return func

    return _identity


def resolve_gold_dir(gold_dir: Path | str | None = None) -> Path:
    """Resolve the Gold Parquet directory from an explicit path or config.ini."""
    if gold_dir is not None:
        return Path(gold_dir)
    try:
        settings = Settings.from_ini()
        return DataPaths.from_root(settings.data_dir).gold_dir
    except FileNotFoundError:
        return PROJECT_ROOT / "data" / "gold"


def _query_gold_parquet(
    parquet_path: Path,
    sql: str,
    params: list[Any],
    empty_schema,
) -> pd.DataFrame:
    if not parquet_path.exists():
        return empty_dataframe(empty_schema)

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        return con.execute(sql, [parquet_path.as_posix(), *params]).df()
    finally:
        con.close()


def query_country_snapshot(
    gold_dir: Path | str | None = None,
    *,
    min_comments: int = 1,
) -> pd.DataFrame:
    """Query latest per-country sentiment snapshot from Gold Parquet via DuckDB."""
    target = resolve_gold_dir(gold_dir) / "country_latest_snapshot.parquet"
    sql = (
        "SELECT * FROM read_parquet(?) "
        "WHERE comment_count >= ? "
        "ORDER BY happiness_value DESC, country ASC"
    )
    return _query_gold_parquet(
        target,
        sql,
        [max(1, int(min_comments))],
        GOLD_COUNTRY_SNAPSHOT_SCHEMA,
    )


def query_country_daily(
    gold_dir: Path | str | None = None,
    *,
    min_comments: int = 1,
) -> pd.DataFrame:
    """Query daily country sentiment time series from Gold Parquet via DuckDB."""
    target = resolve_gold_dir(gold_dir) / "country_daily_sentiment.parquet"
    sql = (
        "SELECT * FROM read_parquet(?) "
        "WHERE comment_count >= ? "
        "ORDER BY comment_date ASC, country ASC"
    )
    return _query_gold_parquet(
        target,
        sql,
        [max(1, int(min_comments))],
        GOLD_COUNTRY_DAILY_SCHEMA,
    )


def query_subreddit_daily(
    gold_dir: Path | str | None = None,
    *,
    min_comments: int = 1,
    country: str | None = None,
) -> pd.DataFrame:
    """Query daily subreddit sentiment statistics from Gold Parquet via DuckDB."""
    target = resolve_gold_dir(gold_dir) / "subreddit_daily_stats.parquet"
    params: list[Any] = [max(1, int(min_comments))]
    sql = "SELECT * FROM read_parquet(?) WHERE comment_count >= ?"
    if country is not None and country.strip():
        sql += " AND country = ?"
        params.append(country.strip())
    sql += " ORDER BY comment_date DESC, comment_count DESC, subreddit ASC"
    return _query_gold_parquet(
        target,
        sql,
        params,
        GOLD_SUBREDDIT_DAILY_SCHEMA,
    )


@_cache_data_ttl(ttl=300)
def load_country_snapshot(
    gold_dir: str | None = None,
    min_comments: int = 1,
) -> pd.DataFrame:
    """Cached wrapper around query_country_snapshot (TTL 300s)."""
    return query_country_snapshot(gold_dir, min_comments=min_comments)


@_cache_data_ttl(ttl=300)
def load_country_daily(
    gold_dir: str | None = None,
    min_comments: int = 1,
) -> pd.DataFrame:
    """Cached wrapper around query_country_daily (TTL 300s)."""
    return query_country_daily(gold_dir, min_comments=min_comments)


@_cache_data_ttl(ttl=300)
def load_subreddit_daily(
    gold_dir: str | None = None,
    min_comments: int = 1,
    country: str | None = None,
) -> pd.DataFrame:
    """Cached wrapper around query_subreddit_daily (TTL 300s)."""
    return query_subreddit_daily(gold_dir, min_comments=min_comments, country=country)
