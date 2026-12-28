import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from src.core.paths import DataPaths
from src.core.settings import Settings
from src.pipeline.silver import run_silver_clean_stage
from src.storage.parquet_io import read_parquet_file, write_partitioned_parquet
from src.storage.schemas import BRONZE_COMMENTS_SCHEMA


def _make_bronze_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_silver_clean_dedupe_quarantine_idempotency_and_incremental_delta(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings(min_comment_length=10, parquet_compression="zstd")
    logger = logging.getLogger("test_silver_clean")

    t1 = datetime(2026, 12, 26, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 26, 11, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 27, 9, 0, 0, tzinfo=UTC)

    batch1 = _make_bronze_df(
        [
            {
                "comment_id": "c1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user_a",
                "body_raw": "Eski sürüm yorum https://old.example.com",
                "score": 1,
                "is_submitter": False,
                "created_utc": t1,
                "ingested_at_utc": t1,
            },
            {
                "comment_id": "c_bot",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "AutoModerator",
                "body_raw": "Bu bir bot mesajıdır.",
                "score": 1,
                "is_submitter": False,
                "created_utc": t1,
                "ingested_at_utc": t1,
            },
            {
                "comment_id": "c_short",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user_b",
                "body_raw": "tamam",
                "score": 0,
                "is_submitter": False,
                "created_utc": t1,
                "ingested_at_utc": t1,
            },
        ]
    )
    batch2 = _make_bronze_df(
        [
            {
                "comment_id": "c1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user_a",
                "body_raw": "Güncel sürüm harika! 😊 https://new.example.com",
                "score": 42,
                "is_submitter": True,
                "created_utc": t1,
                "ingested_at_utc": t2,
            },
            {
                "comment_id": None,
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user_c",
                "body_raw": "Null ID yorumu karantinaya gitmeli.",
                "score": 0,
                "is_submitter": False,
                "created_utc": t2,
                "ingested_at_utc": t2,
            },
        ]
    )

    write_partitioned_parquet(
        batch1,
        paths.bronze_comments,
        "2026-12-26",
        filename="batch_0001.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )
    write_partitioned_parquet(
        batch2,
        paths.bronze_comments,
        "2026-12-26",
        filename="batch_0002.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )

    summary1 = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-26",
        now_utc=t2,
    )
    assert summary1.bronze_candidates == 4
    assert summary1.valid_clean_rows == 1
    assert summary1.quarantined_rows == 3
    assert summary1.clean_parquet_path is not None
    assert summary1.quarantine_parquet_path is not None
    assert not list(paths.silver_dir.rglob("*.tmp"))

    clean_df = read_parquet_file(summary1.clean_parquet_path)
    assert clean_df["comment_id"].tolist() == ["c1"]
    assert clean_df.loc[0, "body_clean"] == "Güncel sürüm harika! 😊"
    assert clean_df.loc[0, "comment_score"] == 42
    assert clean_df.loc[0, "comment_date"] == date(2026, 12, 26)

    q_df = read_parquet_file(summary1.quarantine_parquet_path)
    assert set(q_df["reason"].tolist()) == {
        "bot_or_deleted_author",
        "too_short",
        "missing_required_field",
    }

    # Same-day rerun with no new Bronze data is 100% idempotent
    summary2 = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-26",
        now_utc=t2,
    )
    assert summary2.valid_clean_rows == 1
    assert summary2.quarantined_rows == 3

    # Adding another micro-batch on the same day keeps earlier same-day rows + new row
    batch3 = _make_bronze_df(
        [
            {
                "comment_id": "c2",
                "post_id": "p2",
                "parent_id": "t3_p2",
                "subreddit": "germany",
                "country": "Germany",
                "author": "user_d",
                "body_raw": "Berlin ist heute sehr schön! ☀️",
                "score": 8,
                "is_submitter": False,
                "created_utc": t2,
                "ingested_at_utc": t2,
            }
        ]
    )
    write_partitioned_parquet(
        batch3,
        paths.bronze_comments,
        "2026-12-26",
        filename="batch_0003.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )
    summary3 = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-26",
        now_utc=t2,
    )
    assert summary3.valid_clean_rows == 2
    assert set(read_parquet_file(summary3.clean_parquet_path)["comment_id"]) == {"c1", "c2"}

    # Next-day run with no new Bronze comments skips prior valid + quarantined IDs
    summary_next_empty = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=t3,
    )
    assert summary_next_empty.valid_clean_rows == 0
    assert summary_next_empty.clean_parquet_path is None
    # Note: the null comment_id row cannot be anti-joined by ID, so only non-null IDs are skipped
    assert summary_next_empty.quarantined_rows == 1

    # Adding a new Bronze comment on 2026-12-27 processes ONLY that new comment into clean
    batch_day2 = _make_bronze_df(
        [
            {
                "comment_id": "c3",
                "post_id": "p3",
                "parent_id": "t3_p3",
                "subreddit": "france",
                "country": "France",
                "author": "user_e",
                "body_raw": "Bonjour de Paris, bonne journée!",
                "score": 5,
                "is_submitter": False,
                "created_utc": t3,
                "ingested_at_utc": t3,
            }
        ]
    )
    write_partitioned_parquet(
        batch_day2,
        paths.bronze_comments,
        "2026-12-27",
        filename="batch_0001.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )
    summary_day2 = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=t3,
    )
    assert summary_day2.valid_clean_rows == 1
    assert summary_day2.clean_parquet_path is not None
    assert read_parquet_file(summary_day2.clean_parquet_path)["comment_id"].tolist() == ["c3"]


def test_silver_clean_empty_bronze_returns_zero_summary(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings()
    logger = logging.getLogger("test_silver_clean_empty")

    summary = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
    )
    assert summary.bronze_candidates == 0
    assert summary.valid_clean_rows == 0
    assert summary.quarantined_rows == 0
    assert summary.clean_parquet_path is None
    assert summary.quarantine_parquet_path is None
