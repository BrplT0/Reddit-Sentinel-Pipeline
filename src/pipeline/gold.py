from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb

from src.analyzers.data_aggregator import (
    build_country_daily_sql,
    build_country_snapshot_sql,
    build_scored_dedup_sql,
    build_subreddit_daily_sql,
)
from src.core.paths import DataPaths
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.quality.validators import validate_gold_country_daily
from src.storage.duckdb_store import atomic_duckdb_to_parquet, parquet_glob


@dataclass(frozen=True)
class GoldSummary:
    """Summary metrics produced by the Gold DuckDB aggregation stage."""

    run_date: str
    scored_comments_input: int
    country_daily_rows: int
    country_snapshot_rows: int
    subreddit_daily_rows: int
    country_daily_path: Path | None
    country_snapshot_path: Path | None
    subreddit_daily_path: Path | None
    elapsed_seconds: float = 0.0


def run_gold_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
) -> GoldSummary:
    """Materialize Gold analytical Parquet tables from Silver scored comments using DuckDB."""
    stage_t0 = time.perf_counter()
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    scored_glob = parquet_glob(paths.silver_comments_scored)
    if scored_glob is None:
        logger.info(
            "No scored Silver comments found at %s; skipping Gold stage.",
            paths.silver_comments_scored,
        )
        return GoldSummary(
            run_date=date_str,
            scored_comments_input=0,
            country_daily_rows=0,
            country_snapshot_rows=0,
            subreddit_daily_rows=0,
            country_daily_path=None,
            country_snapshot_path=None,
            subreddit_daily_path=None,
            elapsed_seconds=time.perf_counter() - stage_t0,
        )

    updated_iso = reference_now.isoformat()
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        source_expr = "read_parquet(?, hive_partitioning=true, union_by_name=true)"
        con.execute(
            f"CREATE TEMP TABLE scored_dedup AS {build_scored_dedup_sql(source_expr)}",
            [scored_glob],
        )

        scored_count = int(con.execute("SELECT COUNT(*) FROM scored_dedup").fetchone()[0])
        if scored_count == 0:
            logger.info("No valid scored Silver comments available; skipping Gold write.")
            return GoldSummary(
                run_date=date_str,
                scored_comments_input=0,
                country_daily_rows=0,
                country_snapshot_rows=0,
                subreddit_daily_rows=0,
                country_daily_path=None,
                country_snapshot_path=None,
                subreddit_daily_path=None,
                elapsed_seconds=time.perf_counter() - stage_t0,
            )

        country_daily_sql = build_country_daily_sql("scored_dedup", updated_iso)
        con.execute(f"CREATE TEMP TABLE gold_country_daily AS {country_daily_sql}")

        daily_df = con.execute("SELECT * FROM gold_country_daily").df()
        validate_gold_country_daily(daily_df)

        snapshot_sql = build_country_snapshot_sql("gold_country_daily")
        subreddit_sql = build_subreddit_daily_sql("scored_dedup", updated_iso)

        daily_path = atomic_duckdb_to_parquet(
            con,
            "SELECT * FROM gold_country_daily",
            paths.gold_country_daily,
            compression=settings.parquet_compression,
        )
        snapshot_path = atomic_duckdb_to_parquet(
            con,
            snapshot_sql,
            paths.gold_country_snapshot,
            compression=settings.parquet_compression,
        )
        subreddit_path = atomic_duckdb_to_parquet(
            con,
            subreddit_sql,
            paths.gold_subreddit_daily,
            compression=settings.parquet_compression,
        )

        snapshot_rows = int(
            con.execute(f"SELECT COUNT(*) FROM ({snapshot_sql})").fetchone()[0]
        )
        subreddit_rows = int(
            con.execute(f"SELECT COUNT(*) FROM ({subreddit_sql})").fetchone()[0]
        )
    finally:
        con.close()

    summary = GoldSummary(
        run_date=date_str,
        scored_comments_input=scored_count,
        country_daily_rows=len(daily_df),
        country_snapshot_rows=snapshot_rows,
        subreddit_daily_rows=subreddit_rows,
        country_daily_path=daily_path,
        country_snapshot_path=snapshot_path,
        subreddit_daily_path=subreddit_path,
        elapsed_seconds=time.perf_counter() - stage_t0,
    )
    logger.info(
        "Gold stage complete [%s]: scored_input=%d, country_daily=%d, "
        "country_snapshot=%d, subreddit_daily=%d.",
        summary.run_date,
        summary.scored_comments_input,
        summary.country_daily_rows,
        summary.country_snapshot_rows,
        summary.subreddit_daily_rows,
    )
    return summary
