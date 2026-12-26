from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.core.paths import DataPaths
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.quality.validators import validate_silver_clean
from src.storage.duckdb_store import parquet_glob
from src.storage.parquet_io import write_partitioned_parquet
from src.storage.schemas import SILVER_COMMENTS_CLEAN_SCHEMA, SILVER_QUARANTINE_SCHEMA


@dataclass(frozen=True)
class SilverCleanSummary:
    """Summary metrics produced by the Silver clean & DQ stage."""

    run_date: str
    bronze_candidates: int
    valid_clean_rows: int
    quarantined_rows: int
    clean_parquet_path: Path | None
    quarantine_parquet_path: Path | None


def _query_bronze_candidates(
    *,
    bronze_glob: str,
    clean_glob: str | None,
    quarantine_glob: str | None,
    run_date: str,
) -> pd.DataFrame:
    params: list[Any] = [bronze_glob]
    cte_parts = [
        """
        bronze_dedup AS (
            SELECT
                comment_id,
                post_id,
                parent_id,
                subreddit,
                country,
                author,
                body_raw,
                CAST(score AS BIGINT) AS comment_score,
                is_submitter,
                created_utc,
                ingested_at_utc
            FROM read_parquet(?, hive_partitioning=true, union_by_name=true)
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY CASE
                    WHEN comment_id IS NULL OR TRIM(CAST(comment_id AS VARCHAR)) = ''
                    THEN uuid()::VARCHAR
                    ELSE CAST(comment_id AS VARCHAR)
                END
                ORDER BY ingested_at_utc DESC NULLS LAST
            ) = 1
        )
        """
    ]

    prior_queries: list[str] = []
    if clean_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE comment_id IS NOT NULL "
            "AND TRIM(CAST(comment_id AS VARCHAR)) <> '' "
            "AND CAST(date AS VARCHAR) <> ?"
        )
        params.extend([clean_glob, run_date])

    if quarantine_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE stage = 'silver_clean' "
            "AND comment_id IS NOT NULL "
            "AND TRIM(CAST(comment_id AS VARCHAR)) <> '' "
            "AND CAST(date AS VARCHAR) <> ?"
        )
        params.extend([quarantine_glob, run_date])

    if prior_queries:
        union_sql = "\nUNION\n".join(prior_queries)
        cte_parts.append(f"already_processed AS (\n{union_sql}\n)")
        select_sql = """
            SELECT b.*
            FROM bronze_dedup b
            ANTI JOIN already_processed p
                ON b.comment_id IS NOT NULL
                AND TRIM(CAST(b.comment_id AS VARCHAR)) <> ''
                AND CAST(b.comment_id AS VARCHAR) = p.comment_id
            ORDER BY b.created_utc ASC NULLS LAST, b.comment_id ASC NULLS LAST
        """
    else:
        select_sql = """
            SELECT *
            FROM bronze_dedup
            ORDER BY created_utc ASC NULLS LAST, comment_id ASC NULLS LAST
        """

    sql = f"WITH {', '.join(cte_parts)}\n{select_sql}"

    con = duckdb.connect(":memory:")
    try:
        return con.execute(sql, params).df()
    finally:
        con.close()


def run_silver_clean_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
) -> SilverCleanSummary:
    """Clean, deduplicate, and DQ-validate incremental Bronze comments into Silver."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    bronze_glob = parquet_glob(paths.bronze_comments)
    if bronze_glob is None:
        logger.info(
            "No Bronze comments found at %s; skipping Silver clean stage.",
            paths.bronze_comments,
        )
        return SilverCleanSummary(
            run_date=date_str,
            bronze_candidates=0,
            valid_clean_rows=0,
            quarantined_rows=0,
            clean_parquet_path=None,
            quarantine_parquet_path=None,
        )

    clean_glob = parquet_glob(paths.silver_comments_clean)
    quarantine_glob = parquet_glob(paths.silver_quarantine)

    candidates_df = _query_bronze_candidates(
        bronze_glob=bronze_glob,
        clean_glob=clean_glob,
        quarantine_glob=quarantine_glob,
        run_date=date_str,
    )

    valid_df, quarantine_df = validate_silver_clean(
        candidates_df,
        min_comment_length=settings.min_comment_length,
        run_ts=reference_now,
    )

    clean_target = paths.silver_comments_clean / f"date={date_str}" / "data.parquet"
    if not valid_df.empty:
        clean_path: Path | None = write_partitioned_parquet(
            valid_df,
            paths.silver_comments_clean,
            date_str,
            filename="data.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_COMMENTS_CLEAN_SCHEMA,
        )
    else:
        clean_target.unlink(missing_ok=True)
        clean_path = None

    quarantine_target = paths.silver_quarantine / f"date={date_str}" / "clean_rejected.parquet"
    if not quarantine_df.empty:
        quarantine_path: Path | None = write_partitioned_parquet(
            quarantine_df,
            paths.silver_quarantine,
            date_str,
            filename="clean_rejected.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_QUARANTINE_SCHEMA,
        )
    else:
        quarantine_target.unlink(missing_ok=True)
        quarantine_path = None

    summary = SilverCleanSummary(
        run_date=date_str,
        bronze_candidates=len(candidates_df),
        valid_clean_rows=len(valid_df),
        quarantined_rows=len(quarantine_df),
        clean_parquet_path=clean_path,
        quarantine_parquet_path=quarantine_path,
    )
    logger.info(
        "Silver clean stage complete [%s]: candidates=%d, valid=%d, quarantined=%d.",
        summary.run_date,
        summary.bronze_candidates,
        summary.valid_clean_rows,
        summary.quarantined_rows,
    )
    return summary
