from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from src.checkers.check_subreddits import validate_subreddits
from src.core.paths import DataPaths, resolve_subreddits_csv
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.scrapers.comment_scraper import scrape_comments_bronze
from src.scrapers.subreddit_scraper import scrape_posts_bronze
from src.storage.checkpoints import CheckpointStore


@dataclass(frozen=True)
class BronzeSummary:
    """Summary metrics produced by the Bronze ingestion stage."""

    run_date: str
    approved_subreddits: int
    cached_subreddits: int
    posts_scraped: int
    approved_posts: int
    new_comments: int
    skipped_posts: int
    validation_seconds: float = 0.0
    posts_seconds: float = 0.0
    comments_seconds: float = 0.0
    elapsed_seconds: float = 0.0


def run_bronze_stage(
    *,
    reddit: Any,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    subreddits_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> BronzeSummary:
    """Execute the full Bronze ingestion pipeline: subreddits -> posts -> comments."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()
    checkpoints = CheckpointStore(paths.checkpoints_dir)

    seed_df = subreddits_df if subreddits_df is not None else pd.read_csv(resolve_subreddits_csv())
    stage_t0 = time.perf_counter()

    val_t0 = time.perf_counter()
    validated_df, cache_hits = validate_subreddits(
        seed_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date=date_str,
        now_utc=reference_now,
        sleep_fn=sleep_fn,
    )
    validation_seconds = time.perf_counter() - val_t0
    approved_subreddits = int(validated_df["approved"].sum()) if not validated_df.empty else 0

    posts_t0 = time.perf_counter()
    posts_df = scrape_posts_bronze(
        validated_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        checkpoints=checkpoints,
        run_date=date_str,
        now_utc=reference_now,
        sleep_fn=sleep_fn,
    )
    posts_seconds = time.perf_counter() - posts_t0
    approved_posts = int(posts_df["approved"].sum()) if not posts_df.empty else 0

    comments_t0 = time.perf_counter()
    new_comments_df, skipped_posts = scrape_comments_bronze(
        posts_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        checkpoints=checkpoints,
        run_date=date_str,
        now_utc=reference_now,
        sleep_fn=sleep_fn,
    )
    comments_seconds = time.perf_counter() - comments_t0
    elapsed_seconds = time.perf_counter() - stage_t0

    summary = BronzeSummary(
        run_date=date_str,
        approved_subreddits=approved_subreddits,
        cached_subreddits=cache_hits,
        posts_scraped=len(posts_df),
        approved_posts=approved_posts,
        new_comments=len(new_comments_df),
        skipped_posts=skipped_posts,
        validation_seconds=validation_seconds,
        posts_seconds=posts_seconds,
        comments_seconds=comments_seconds,
        elapsed_seconds=elapsed_seconds,
    )
    logger.info(
        "Bronze stage complete [%s]: approved_subs=%d (cached=%d), posts=%d (approved=%d), "
        "new_comments=%d, skipped_posts=%d.",
        summary.run_date,
        summary.approved_subreddits,
        summary.cached_subreddits,
        summary.posts_scraped,
        summary.approved_posts,
        summary.new_comments,
        summary.skipped_posts,
    )
    return summary
