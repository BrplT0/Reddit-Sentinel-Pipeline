from __future__ import annotations

import ast
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from src.dashboard.data_loader import (
    load_country_daily,
    load_country_snapshot,
    load_dataset_summary,
    load_subreddit_daily,
    query_country_daily,
    query_country_snapshot,
    query_dataset_summary,
    query_subreddit_daily,
)
from src.storage.parquet_io import atomic_write_parquet
from src.storage.schemas import (
    GOLD_COUNTRY_DAILY_SCHEMA,
    GOLD_COUNTRY_SNAPSHOT_SCHEMA,
    GOLD_SUBREDDIT_DAILY_SCHEMA,
)

TS = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


def _write_gold_fixtures(gold_dir: Path) -> None:
    gold_dir.mkdir(parents=True, exist_ok=True)
    daily_df = pd.DataFrame(
        [
            {
                "country": "Turkey",
                "comment_date": date(2026, 12, 26),
                "comment_count": 50,
                "subreddit_count": 2,
                "post_count": 5,
                "happiness_value": 0.35,
                "avg_polarity": 0.40,
                "avg_confidence": 0.85,
                "positive_count": 30,
                "neutral_count": 10,
                "negative_count": 10,
                "positive_ratio": 0.60,
                "neutral_ratio": 0.20,
                "negative_ratio": 0.20,
                "updated_at_utc": TS,
            },
            {
                "country": "Iceland",
                "comment_date": date(2026, 12, 26),
                "comment_count": 3,
                "subreddit_count": 1,
                "post_count": 1,
                "happiness_value": 0.90,
                "avg_polarity": 1.00,
                "avg_confidence": 0.90,
                "positive_count": 3,
                "neutral_count": 0,
                "negative_count": 0,
                "positive_ratio": 1.0,
                "neutral_ratio": 0.0,
                "negative_ratio": 0.0,
                "updated_at_utc": TS,
            },
        ]
    )
    snap_df = daily_df.copy()
    snap_df["previous_happiness_value"] = [0.20, None]
    snap_df["happiness_delta"] = [0.15, None]
    snap_df = snap_df[
        [field.name for field in GOLD_COUNTRY_SNAPSHOT_SCHEMA]
    ]

    sub_df = pd.DataFrame(
        [
            {
                "country": "Turkey",
                "subreddit": "turkey",
                "comment_date": date(2026, 12, 26),
                "comment_count": 40,
                "post_count": 4,
                "happiness_value": 0.30,
                "avg_polarity": 0.35,
                "avg_confidence": 0.84,
                "positive_count": 22,
                "neutral_count": 10,
                "negative_count": 8,
                "positive_ratio": 0.55,
                "neutral_ratio": 0.25,
                "negative_ratio": 0.20,
                "updated_at_utc": TS,
            },
            {
                "country": "Iceland",
                "subreddit": "iceland",
                "comment_date": date(2026, 12, 26),
                "comment_count": 3,
                "post_count": 1,
                "happiness_value": 0.90,
                "avg_polarity": 1.00,
                "avg_confidence": 0.90,
                "positive_count": 3,
                "neutral_count": 0,
                "negative_count": 0,
                "positive_ratio": 1.0,
                "neutral_ratio": 0.0,
                "negative_ratio": 0.0,
                "updated_at_utc": TS,
            },
        ]
    )

    atomic_write_parquet(
        daily_df, gold_dir / "country_daily_sentiment.parquet", schema=GOLD_COUNTRY_DAILY_SCHEMA
    )
    atomic_write_parquet(
        snap_df, gold_dir / "country_latest_snapshot.parquet", schema=GOLD_COUNTRY_SNAPSHOT_SCHEMA
    )
    atomic_write_parquet(
        sub_df, gold_dir / "subreddit_daily_stats.parquet", schema=GOLD_SUBREDDIT_DAILY_SCHEMA
    )


def test_dashboard_data_loader_filters_gold_parquet(tmp_path: Path):
    gold_dir = tmp_path / "gold"
    _write_gold_fixtures(gold_dir)

    snap_all = query_country_snapshot(gold_dir, min_comments=1)
    assert snap_all["country"].tolist() == ["Iceland", "Turkey"]

    snap_min10 = load_country_snapshot(gold_dir.as_posix(), min_comments=10)
    assert snap_min10["country"].tolist() == ["Turkey"]

    daily_min10 = load_country_daily(gold_dir.as_posix(), min_comments=10)
    assert daily_min10["country"].tolist() == ["Turkey"]

    sub_tr = query_subreddit_daily(gold_dir, min_comments=1, country="Turkey")
    assert sub_tr["subreddit"].tolist() == ["turkey"]

    sub_min10 = load_subreddit_daily(gold_dir.as_posix(), min_comments=10)
    assert sub_min10["subreddit"].tolist() == ["turkey"]

    summary = load_dataset_summary(gold_dir.as_posix())
    assert summary["total_scored_comments"] == 53
    assert summary["latest_day_comments"] == 53
    assert summary["latest_pull_raw_comments"] is None
    assert summary["latest_pull_clean_comments"] is None


def test_dashboard_dataset_summary_reads_bronze_and_silver_metadata(tmp_path: Path):
    gold_dir = tmp_path / "gold"
    _write_gold_fixtures(gold_dir)

    bronze_part = tmp_path / "bronze" / "comments" / "date=2026-12-26"
    bronze_part.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"comment_id": ["c1", "c2", "c3", "c4"]}).to_parquet(
        bronze_part / "part.parquet", index=False
    )

    silver_part = tmp_path / "silver" / "comments_clean" / "date=2026-12-26"
    silver_part.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"comment_id": ["c1", "c2", "c3"]}).to_parquet(
        silver_part / "part.parquet", index=False
    )

    summary = query_dataset_summary(gold_dir)
    assert summary["total_scored_comments"] == 53
    assert summary["latest_day_comments"] == 53
    assert summary["latest_pull_date"] == "2026-12-26"
    assert summary["latest_pull_raw_comments"] == 4
    assert summary["total_scraped_comments"] == 4
    assert summary["latest_pull_clean_comments"] == 3
    assert summary["total_clean_comments"] == 3


def test_dashboard_data_loader_missing_dir_returns_empty_typed_frames(tmp_path: Path):
    missing_dir = tmp_path / "no_gold_yet"
    snap = query_country_snapshot(missing_dir)
    daily = query_country_daily(missing_dir)
    sub = query_subreddit_daily(missing_dir)

    assert snap.empty and "happiness_delta" in snap.columns
    assert daily.empty and "comment_date" in daily.columns
    assert sub.empty and "subreddit" in sub.columns


def test_dashboard_app_has_valid_syntax_and_no_legacy_csv_reads():
    app_path = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(app_path))

    assert "LIVE_DIR" not in source
    assert "TIMESERIES_DIR" not in source
    assert "read_csv" not in source


def test_dashboard_app_bootstrap_imports_src_without_pythonpath(tmp_path: Path):
    app_path = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "app.py"
    code = (
        f"import pathlib, sys; "
        f"p = pathlib.Path({str(app_path)!r}).resolve(); "
        f"root = p.parents[2]; "
        f"sys.path.insert(0, str(root)) if str(root) not in sys.path else None; "
        f"from src.dashboard.data_loader import resolve_gold_dir; "
        f"print(resolve_gold_dir())"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "gold" in result.stdout.strip()
