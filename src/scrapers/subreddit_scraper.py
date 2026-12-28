from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from prawcore.exceptions import Forbidden, NotFound, Redirect

from src.core.connect_reddit import connect_reddit
from src.core.logger import setup_logger
from src.core.paths import DataPaths
from src.core.retry import call_with_retry
from src.core.settings import Settings
from src.core.timeutils import from_unix_utc, utc_now
from src.storage.checkpoints import CheckpointStore
from src.storage.duckdb_store import query_dataset
from src.storage.parquet_io import write_partitioned_parquet
from src.storage.schemas import BRONZE_POSTS_SCHEMA, empty_dataframe


def extract_raw_post(
    post: Any,
    *,
    subreddit_name: str,
    country: str,
    category: str,
    post_comment_approve_limit: int,
    ingested_at_utc: datetime,
) -> dict[str, Any]:
    """Extract a lossless raw post record preserving text, quotes, newlines, and UTC time."""
    author_obj = getattr(post, "author", None)
    author_name = getattr(author_obj, "name", None) if author_obj is not None else None
    author = str(author_name) if author_name else "[deleted]"

    num_comments = int(getattr(post, "num_comments", 0) or 0)
    permalink_attr = getattr(post, "permalink", None)
    if permalink_attr and str(permalink_attr).startswith("/"):
        permalink = f"https://www.reddit.com{permalink_attr}"
    elif permalink_attr:
        permalink = str(permalink_attr)
    else:
        permalink = f"https://www.reddit.com/r/{subreddit_name}/comments/{post.id}"

    return {
        "post_id": str(post.id),
        "subreddit": subreddit_name,
        "country": country,
        "category": category,
        "author": author,
        "title_raw": str(getattr(post, "title", "") or ""),
        "selftext_raw": str(getattr(post, "selftext", "") or ""),
        "score": int(getattr(post, "score", 0) or 0),
        "upvote_ratio": float(getattr(post, "upvote_ratio", 0.0) or 0.0),
        "num_comments": num_comments,
        "over_18": bool(getattr(post, "over_18", False)),
        "permalink": permalink,
        "created_utc": from_unix_utc(post.created_utc),
        "ingested_at_utc": ingested_at_utc,
        "approved": num_comments >= post_comment_approve_limit,
    }


def scrape_posts_bronze(
    subreddits_df: pd.DataFrame,
    *,
    reddit: Any,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    checkpoints: CheckpointStore | None = None,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Scrape approved subreddits into partitioned Bronze Parquet with per-sub checkpoints."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    cutoff_utc = reference_now - timedelta(days=settings.comment_max_days)
    cp = checkpoints or CheckpointStore(paths.checkpoints_dir)

    if subreddits_df.empty:
        logger.warning("Subreddit DataFrame is empty; skipping Bronze post scraping.")
        return empty_dataframe(BRONZE_POSTS_SCHEMA)

    approved_subs = subreddits_df[subreddits_df["approved"] == True]  # noqa: E712
    logger.info(
        "Scraping Bronze posts after %s UTC for %d approved subreddits.",
        cutoff_utc.strftime("%Y-%m-%d %H:%M"),
        len(approved_subs),
    )

    for row in approved_subs.itertuples(index=False):
        subreddit_name = str(getattr(row, "subreddit", "") or "").strip()
        country = str(getattr(row, "country", "") or "").strip()
        category = str(getattr(row, "category", settings.category) or settings.category).strip()
        if not subreddit_name:
            continue

        sub_key = subreddit_name.lower()
        if cp.is_completed("bronze_posts", date_str, sub_key):
            logger.info("Checkpoint skip for posts in r/%s.", subreddit_name)
            continue

        def _fetch_sub_posts(
            name: str = subreddit_name,
            ctry: str = country,
            cat: str = category,
        ) -> list[dict[str, Any]]:
            sub = reddit.subreddit(name)
            collected: list[dict[str, Any]] = []
            for post in sub.new(limit=settings.post_limit):
                post_created = from_unix_utc(post.created_utc)
                if post_created < cutoff_utc:
                    break
                collected.append(
                    extract_raw_post(
                        post,
                        subreddit_name=name,
                        country=ctry,
                        category=cat,
                        post_comment_approve_limit=settings.post_comment_approve_limit,
                        ingested_at_utc=reference_now,
                    )
                )
            return collected

        try:
            sub_posts = call_with_retry(
                _fetch_sub_posts,
                logger=logger,
                operation_name=f"scrape_posts(r/{subreddit_name})",
                max_retries=settings.max_retries,
                base_delay=settings.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
        except (Redirect, NotFound, Forbidden):
            logger.warning("Subreddit r/%s inaccessible during post scrape.", subreddit_name)
            continue
        except Exception as exc:
            logger.error("Failed scraping posts from r/%s: %s", subreddit_name, exc)
            continue

        if sub_posts:
            sub_df = pd.DataFrame(sub_posts)
            write_partitioned_parquet(
                sub_df,
                paths.bronze_posts,
                date_str,
                filename=f"part_{sub_key}.parquet",
                compression=settings.parquet_compression,
                schema=BRONZE_POSTS_SCHEMA,
            )

        cp.mark_completed(
            "bronze_posts",
            date_str,
            sub_key,
            metadata={"posts": len(sub_posts)},
        )
        logger.info("Scraped %d raw posts from r/%s.", len(sub_posts), subreddit_name)

    partition_dir = paths.partition_dir(paths.bronze_posts, date_str)
    combined = query_dataset(partition_dir)
    if combined.empty:
        return empty_dataframe(BRONZE_POSTS_SCHEMA)

    if "ingested_at_utc" in combined.columns:
        combined = combined.sort_values("ingested_at_utc")
    return combined.drop_duplicates(subset=["post_id"], keep="last").reset_index(drop=True)


def main(
    subreddits: pd.DataFrame,
    logger: logging.Logger | None = None,
    reddit: Any = None,
    post_limit: int | None = None,
    post_comment_approve_limit: int | None = None,
    scrape_till: datetime | None = None,
) -> pd.DataFrame:
    if logger is None:
        logger = setup_logger()
    if reddit is None:
        reddit = connect_reddit(logger)

    settings = Settings.from_ini()
    if post_limit is not None or post_comment_approve_limit is not None:
        settings = Settings(
            **{
                **settings.__dict__,
                "post_limit": post_limit if post_limit is not None else settings.post_limit,
                "post_comment_approve_limit": (
                    post_comment_approve_limit
                    if post_comment_approve_limit is not None
                    else settings.post_comment_approve_limit
                ),
            }
        )

    paths = DataPaths.from_root(settings.data_dir)
    paths.ensure_dirs()
    return scrape_posts_bronze(
        subreddits,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
    )
