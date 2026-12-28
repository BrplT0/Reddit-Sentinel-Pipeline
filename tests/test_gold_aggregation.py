from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from src.core.paths import DataPaths
from src.core.settings import Settings
from src.pipeline.gold import run_gold_stage
from src.storage.parquet_io import read_parquet_file, write_partitioned_parquet
from src.storage.schemas import SILVER_COMMENTS_SCORED_SCHEMA

RUN_TS = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


def _scored_row(
    comment_id: str,
    *,
    post_id: str = "p1",
    subreddit: str = "turkey",
    country: str = "Turkey",
    created_utc: datetime,
    sentiment_label: str = "POSITIVE",
    sentiment_score: float = 0.80,
    polarity: float = 1.0,
    weighted_sentiment: float = 0.80,
    scored_at_utc: datetime = RUN_TS,
    model_name: str = "roberta",
) -> dict:
    return {
        "comment_id": comment_id,
        "post_id": post_id,
        "parent_id": "t3_" + post_id,
        "subreddit": subreddit,
        "country": country,
        "author": "user1",
        "body_raw": "Sample comment body.",
        "body_clean": "Sample comment body.",
        "comment_score": 5,
        "is_submitter": False,
        "created_utc": created_utc,
        "comment_date": created_utc.date(),
        "cleaned_at_utc": scored_at_utc,
        "sentiment_label": sentiment_label,
        "sentiment_score": sentiment_score,
        "polarity": polarity,
        "weighted_sentiment": weighted_sentiment,
        "model_name": model_name,
        "scored_at_utc": scored_at_utc,
    }


def test_gold_stage_groups_by_utc_comment_date_and_deduplicates(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings(parquet_compression="zstd")
    logger = logging.getLogger("test_gold")

    # All ingested under date=2026-12-27 partition, but created_utc spans 2026-12-25 & 2026-12-26.
    part1 = pd.DataFrame(
        [
            _scored_row(
                "c1",
                post_id="p1",
                subreddit="turkey",
                country="Turkey",
                created_utc=datetime(2026, 12, 25, 23, 45, 0, tzinfo=UTC),
                sentiment_label="NEGATIVE",
                sentiment_score=0.60,
                polarity=-1.0,
                weighted_sentiment=-0.60,
                scored_at_utc=datetime(2026, 12, 27, 8, 0, 0, tzinfo=UTC),
            ),
            _scored_row(
                "c2",
                post_id="p1",
                subreddit="turkey",
                country="Turkey",
                created_utc=datetime(2026, 12, 26, 10, 0, 0, tzinfo=UTC),
                sentiment_label="POSITIVE",
                sentiment_score=0.80,
                polarity=1.0,
                weighted_sentiment=0.80,
                scored_at_utc=datetime(2026, 12, 27, 8, 0, 0, tzinfo=UTC),
            ),
            _scored_row(
                "c3",
                post_id="p2",
                subreddit="istanbul",
                country="Turkey",
                created_utc=datetime(2026, 12, 26, 11, 0, 0, tzinfo=UTC),
                sentiment_label="NEUTRAL",
                sentiment_score=0.50,
                polarity=0.0,
                weighted_sentiment=0.0,
                scored_at_utc=datetime(2026, 12, 27, 8, 0, 0, tzinfo=UTC),
            ),
            _scored_row(
                "g1",
                post_id="pg1",
                subreddit="germany",
                country="Germany",
                created_utc=datetime(2026, 12, 26, 14, 0, 0, tzinfo=UTC),
                sentiment_label="NEGATIVE",
                sentiment_score=0.40,
                polarity=-1.0,
                weighted_sentiment=-0.40,
                scored_at_utc=datetime(2026, 12, 27, 8, 0, 0, tzinfo=UTC),
            ),
        ]
    )

    # Newer scoring result for c1 overrides the earlier partition row (-0.60 -> +0.20).
    part2 = pd.DataFrame(
        [
            _scored_row(
                "c1",
                post_id="p1",
                subreddit="turkey",
                country="Turkey",
                created_utc=datetime(2026, 12, 25, 23, 45, 0, tzinfo=UTC),
                sentiment_label="POSITIVE",
                sentiment_score=0.20,
                polarity=1.0,
                weighted_sentiment=0.20,
                scored_at_utc=datetime(2026, 12, 27, 10, 0, 0, tzinfo=UTC),
            )
        ]
    )

    write_partitioned_parquet(
        part1,
        paths.silver_comments_scored,
        "2026-12-27",
        filename="part_0001.parquet",
        schema=SILVER_COMMENTS_SCORED_SCHEMA,
    )
    write_partitioned_parquet(
        part2,
        paths.silver_comments_scored,
        "2026-12-27",
        filename="part_0002.parquet",
        schema=SILVER_COMMENTS_SCORED_SCHEMA,
    )

    summary = run_gold_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=RUN_TS,
    )

    assert summary.scored_comments_input == 4
    assert summary.country_daily_rows == 3
    assert summary.country_snapshot_rows == 2
    assert summary.subreddit_daily_rows == 4
    assert not list(paths.gold_dir.glob("*.tmp*"))

    daily_df = read_parquet_file(paths.gold_country_daily)
    # No row should be grouped under ingestion partition date 2026-12-27.
    daily_dates = {pd.Timestamp(d).date() for d in daily_df["comment_date"]}
    assert daily_dates == {date(2026, 12, 25), date(2026, 12, 26)}

    tr_25 = daily_df[
        (daily_df["country"] == "Turkey")
        & (pd.to_datetime(daily_df["comment_date"]).dt.date == date(2026, 12, 25))
    ].iloc[0]
    assert int(tr_25["comment_count"]) == 1
    assert tr_25["happiness_value"] == pytest.approx(0.20)
    assert tr_25["positive_ratio"] == pytest.approx(1.0)

    tr_26 = daily_df[
        (daily_df["country"] == "Turkey")
        & (pd.to_datetime(daily_df["comment_date"]).dt.date == date(2026, 12, 26))
    ].iloc[0]
    assert int(tr_26["comment_count"]) == 2
    assert int(tr_26["subreddit_count"]) == 2
    assert int(tr_26["post_count"]) == 2
    assert tr_26["happiness_value"] == pytest.approx(0.40)
    ratio_sum = tr_26["positive_ratio"] + tr_26["neutral_ratio"] + tr_26["negative_ratio"]
    assert ratio_sum == pytest.approx(1.0)

    snapshot_df = read_parquet_file(paths.gold_country_snapshot)
    tr_snap = snapshot_df[snapshot_df["country"] == "Turkey"].iloc[0]
    assert pd.Timestamp(tr_snap["comment_date"]).date() == date(2026, 12, 26)
    assert tr_snap["previous_happiness_value"] == pytest.approx(0.20)
    assert tr_snap["happiness_delta"] == pytest.approx(0.20)

    de_snap = snapshot_df[snapshot_df["country"] == "Germany"].iloc[0]
    assert pd.Timestamp(de_snap["comment_date"]).date() == date(2026, 12, 26)
    assert pd.isna(de_snap["previous_happiness_value"])
    assert pd.isna(de_snap["happiness_delta"])

    sub_df = read_parquet_file(paths.gold_subreddit_daily)
    assert set(sub_df["subreddit"]) == {"turkey", "istanbul", "germany"}


def test_gold_stage_empty_silver_returns_zero_without_error(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings()
    logger = logging.getLogger("test_gold_empty")

    summary = run_gold_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=RUN_TS,
    )
    assert summary.scored_comments_input == 0
    assert summary.country_daily_rows == 0
    assert summary.country_snapshot_rows == 0
    assert summary.subreddit_daily_rows == 0
    assert summary.country_daily_path is None
    assert not paths.gold_country_daily.exists()
