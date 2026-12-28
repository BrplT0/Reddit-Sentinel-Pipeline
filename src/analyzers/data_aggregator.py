from __future__ import annotations

from datetime import datetime

import duckdb
import pandas as pd

from src.core.timeutils import utc_now
from src.storage.schemas import (
    GOLD_COUNTRY_DAILY_SCHEMA,
    GOLD_COUNTRY_SNAPSHOT_SCHEMA,
    GOLD_SUBREDDIT_DAILY_SCHEMA,
    empty_dataframe,
)


def build_scored_dedup_sql(source_expr: str) -> str:
    """Return SQL that filters valid scored comments and deduplicates by comment_id."""
    return f"""
        SELECT
            CAST(comment_id AS VARCHAR) AS comment_id,
            CAST(post_id AS VARCHAR) AS post_id,
            TRIM(CAST(subreddit AS VARCHAR)) AS subreddit,
            TRIM(CAST(country AS VARCHAR)) AS country,
            CAST(created_utc AS TIMESTAMPTZ) AS created_utc,
            CAST(CAST(created_utc AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS DATE) AS comment_date,
            UPPER(TRIM(CAST(sentiment_label AS VARCHAR))) AS sentiment_label,
            CAST(sentiment_score AS DOUBLE) AS sentiment_score,
            CAST(polarity AS DOUBLE) AS polarity,
            CAST(weighted_sentiment AS DOUBLE) AS weighted_sentiment,
            CAST(scored_at_utc AS TIMESTAMPTZ) AS scored_at_utc
        FROM {source_expr}
        WHERE comment_id IS NOT NULL
            AND TRIM(CAST(comment_id AS VARCHAR)) <> ''
            AND country IS NOT NULL
            AND TRIM(CAST(country AS VARCHAR)) <> ''
            AND subreddit IS NOT NULL
            AND TRIM(CAST(subreddit AS VARCHAR)) <> ''
            AND created_utc IS NOT NULL
            AND UPPER(TRIM(CAST(sentiment_label AS VARCHAR))) IN ('POSITIVE', 'NEUTRAL', 'NEGATIVE')
            AND weighted_sentiment IS NOT NULL
            AND NOT isnan(CAST(weighted_sentiment AS DOUBLE))
            AND CAST(weighted_sentiment AS DOUBLE) BETWEEN -1.0 AND 1.0
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY CAST(comment_id AS VARCHAR)
            ORDER BY scored_at_utc DESC NULLS LAST
        ) = 1
    """


def build_country_daily_sql(source_relation: str, updated_iso: str) -> str:
    """Return pure DuckDB SQL aggregating scored comments to daily country sentiment."""
    escaped_ts = updated_iso.replace("'", "''")
    return f"""
        SELECT
            country,
            comment_date,
            COUNT(*)::BIGINT AS comment_count,
            COUNT(DISTINCT subreddit)::BIGINT AS subreddit_count,
            COUNT(DISTINCT post_id)::BIGINT AS post_count,
            LEAST(1.0, GREATEST(-1.0, AVG(CAST(weighted_sentiment AS DOUBLE)))) AS happiness_value,
            LEAST(1.0, GREATEST(-1.0, AVG(CAST(polarity AS DOUBLE)))) AS avg_polarity,
            LEAST(1.0, GREATEST(0.0, AVG(CAST(sentiment_score AS DOUBLE)))) AS avg_confidence,
            COUNT(*) FILTER (WHERE sentiment_label = 'POSITIVE')::BIGINT AS positive_count,
            COUNT(*) FILTER (WHERE sentiment_label = 'NEUTRAL')::BIGINT AS neutral_count,
            COUNT(*) FILTER (WHERE sentiment_label = 'NEGATIVE')::BIGINT AS negative_count,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'POSITIVE')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS positive_ratio,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'NEUTRAL')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS neutral_ratio,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'NEGATIVE')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS negative_ratio,
            CAST('{escaped_ts}' AS TIMESTAMPTZ) AS updated_at_utc
        FROM {source_relation}
        GROUP BY country, comment_date
        ORDER BY comment_date DESC, country ASC
    """


def build_country_snapshot_sql(daily_relation: str) -> str:
    """Return pure DuckDB SQL selecting each country's latest day with prior-day delta."""
    return f"""
        WITH with_lag AS (
            SELECT
                country,
                comment_date,
                comment_count,
                subreddit_count,
                post_count,
                happiness_value,
                LAG(happiness_value) OVER (
                    PARTITION BY country
                    ORDER BY comment_date ASC
                ) AS previous_happiness_value,
                happiness_value - LAG(happiness_value) OVER (
                    PARTITION BY country
                    ORDER BY comment_date ASC
                ) AS happiness_delta,
                avg_polarity,
                avg_confidence,
                positive_count,
                neutral_count,
                negative_count,
                positive_ratio,
                neutral_ratio,
                negative_ratio,
                updated_at_utc
            FROM {daily_relation}
        )
        SELECT *
        FROM with_lag
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY country
            ORDER BY comment_date DESC
        ) = 1
        ORDER BY country ASC
    """


def build_subreddit_daily_sql(source_relation: str, updated_iso: str) -> str:
    """Return pure DuckDB SQL aggregating scored comments to daily subreddit stats."""
    escaped_ts = updated_iso.replace("'", "''")
    return f"""
        SELECT
            country,
            subreddit,
            comment_date,
            COUNT(*)::BIGINT AS comment_count,
            COUNT(DISTINCT post_id)::BIGINT AS post_count,
            LEAST(1.0, GREATEST(-1.0, AVG(CAST(weighted_sentiment AS DOUBLE)))) AS happiness_value,
            LEAST(1.0, GREATEST(-1.0, AVG(CAST(polarity AS DOUBLE)))) AS avg_polarity,
            LEAST(1.0, GREATEST(0.0, AVG(CAST(sentiment_score AS DOUBLE)))) AS avg_confidence,
            COUNT(*) FILTER (WHERE sentiment_label = 'POSITIVE')::BIGINT AS positive_count,
            COUNT(*) FILTER (WHERE sentiment_label = 'NEUTRAL')::BIGINT AS neutral_count,
            COUNT(*) FILTER (WHERE sentiment_label = 'NEGATIVE')::BIGINT AS negative_count,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'POSITIVE')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS positive_ratio,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'NEUTRAL')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS neutral_ratio,
            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COUNT(*) FILTER (WHERE sentiment_label = 'NEGATIVE')::DOUBLE
                    / COUNT(*)::DOUBLE
                )
            ) AS negative_ratio,
            CAST('{escaped_ts}' AS TIMESTAMPTZ) AS updated_at_utc
        FROM {source_relation}
        GROUP BY country, subreddit, comment_date
        ORDER BY comment_date DESC, country ASC, subreddit ASC
    """


def aggregate_country_daily(
    scored_df: pd.DataFrame,
    *,
    updated_at_utc: datetime | None = None,
) -> pd.DataFrame:
    """Aggregate a scored comments DataFrame to country daily sentiment via DuckDB."""
    if scored_df.empty:
        return empty_dataframe(GOLD_COUNTRY_DAILY_SCHEMA)

    ref_ts = updated_at_utc or utc_now()
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.register("scored_input", scored_df)
        con.execute(f"CREATE TEMP TABLE scored_dedup AS {build_scored_dedup_sql('scored_input')}")
        return con.execute(build_country_daily_sql("scored_dedup", ref_ts.isoformat())).df()
    finally:
        con.close()


def aggregate_country_snapshot(country_daily_df: pd.DataFrame) -> pd.DataFrame:
    """Select the latest available day per country with previous-day delta via DuckDB."""
    if country_daily_df.empty:
        return empty_dataframe(GOLD_COUNTRY_SNAPSHOT_SCHEMA)

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.register("daily_input", country_daily_df)
        return con.execute(build_country_snapshot_sql("daily_input")).df()
    finally:
        con.close()


def aggregate_subreddit_daily(
    scored_df: pd.DataFrame,
    *,
    updated_at_utc: datetime | None = None,
) -> pd.DataFrame:
    """Aggregate a scored comments DataFrame to subreddit daily stats via DuckDB."""
    if scored_df.empty:
        return empty_dataframe(GOLD_SUBREDDIT_DAILY_SCHEMA)

    ref_ts = updated_at_utc or utc_now()
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.register("scored_input", scored_df)
        con.execute(f"CREATE TEMP TABLE scored_dedup AS {build_scored_dedup_sql('scored_input')}")
        return con.execute(build_subreddit_daily_sql("scored_dedup", ref_ts.isoformat())).df()
    finally:
        con.close()
