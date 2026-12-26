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
    approved_subreddits = int(validated_df["approved"].sum()) if not validated_df.empty else 0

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
    approved_posts = int(posts_df["approved"].sum()) if not posts_df.empty else 0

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

    summary = BronzeSummary(
        run_date=date_str,
        approved_subreddits=approved_subreddits,
        cached_subreddits=cache_hits,
        posts_scraped=len(posts_df),
        approved_posts=approved_posts,
        new_comments=len(new_comments_df),
        skipped_posts=skipped_posts,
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
