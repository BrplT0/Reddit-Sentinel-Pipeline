from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import pandas as pd
from praw.models import MoreComments

from src.core.connect_reddit import connect_reddit
from src.core.logger import setup_logger
from src.core.paths import DataPaths
from src.core.retry import call_with_retry
from src.core.settings import Settings
from src.core.timeutils import from_unix_utc, utc_now
from src.storage.checkpoints import CheckpointStore
from src.storage.duckdb_store import parquet_glob
from src.storage.parquet_io import write_partitioned_parquet
from src.storage.schemas import BRONZE_COMMENTS_SCHEMA, empty_dataframe


def extract_raw_comment(
    comment: Any,
    *,
    post_id: str,
    subreddit: str,
    country: str,
    ingested_at_utc: datetime,
) -> dict[str, Any] | None:
    """Extract a lossless raw comment record, skipping MoreComments placeholders."""
    if (
        isinstance(comment, MoreComments)
        or not hasattr(comment, "body")
        or not hasattr(comment, "created_utc")
    ):
        return None

    author_obj = getattr(comment, "author", None)
    author_name = getattr(author_obj, "name", None) if author_obj is not None else None
    author = str(author_name) if author_name else "[deleted]"

    body_val = getattr(comment, "body", "")
    body_raw = "" if body_val is None else str(body_val)

    return {
        "comment_id": str(comment.id),
        "post_id": post_id,
        "parent_id": str(getattr(comment, "parent_id", "") or ""),
        "subreddit": subreddit,
        "country": country,
        "author": author,
        "body_raw": body_raw,
        "score": int(getattr(comment, "score", 0) or 0),
        "is_submitter": bool(getattr(comment, "is_submitter", False)),
        "created_utc": from_unix_utc(comment.created_utc),
        "ingested_at_utc": ingested_at_utc,
    }


def _load_existing_comment_ids(bronze_comments_dir: Path) -> set[str]:
    glob_pattern = parquet_glob(bronze_comments_dir)
    if glob_pattern is None:
        return set()

    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(
            "SELECT DISTINCT comment_id FROM read_parquet(?, hive_partitioning=true) "
            "WHERE comment_id IS NOT NULL",
            [glob_pattern],
        ).fetchall()
    finally:
        con.close()
    return {str(row[0]) for row in rows}


def scrape_comments_bronze(
    posts_df: pd.DataFrame,
    *,
    reddit: Any,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    checkpoints: CheckpointStore | None = None,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, int]:
    """Incrementally scrape new raw comments into batched Bronze Parquet with checkpoints."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    cp = checkpoints or CheckpointStore(paths.checkpoints_dir)

    if posts_df.empty:
        logger.warning("Input DataFrame 'posts_df' is empty; skipping comment scrape.")
        return empty_dataframe(BRONZE_COMMENTS_SCHEMA), 0

    approved_posts = posts_df[posts_df["approved"] == True]  # noqa: E712
    if approved_posts.empty:
        logger.info("No approved posts to scrape comments from.")
        return empty_dataframe(BRONZE_COMMENTS_SCHEMA), 0

    seen_comment_ids = _load_existing_comment_ids(paths.bronze_comments)
    completed_today = cp.get_completed_ids("bronze_comments", date_str)

    batch_rows: list[dict[str, Any]] = []
    batch_posts: list[tuple[str, int]] = []
    all_new_rows: list[dict[str, Any]] = []
    skipped_posts = 0
    batch_seq = 0

    def _flush_batch() -> None:
        nonlocal batch_seq
        if not batch_posts:
            return

        if batch_rows:
            batch_seq += 1
            batch_df = pd.DataFrame(batch_rows)
            filename = f"batch_{batch_seq:04d}_{uuid4().hex[:8]}.parquet"
            write_partitioned_parquet(
                batch_df,
                paths.bronze_comments,
                date_str,
                filename=filename,
                compression=settings.parquet_compression,
                schema=BRONZE_COMMENTS_SCHEMA,
            )
            for row in batch_rows:
                seen_comment_ids.add(row["comment_id"])
            all_new_rows.extend(batch_rows)

        post_ids = [pid for pid, _ in batch_posts]
        cp.mark_batch_completed("bronze_comments", date_str, post_ids)
        cp.mark_batch_completed_with_metadata(
            "post_comment_watermarks",
            "global",
            {pid: {"num_comments": num_c} for pid, num_c in batch_posts},
        )
        batch_rows.clear()
        batch_posts.clear()

    batch_seen_ids: set[str] = set()
    total_posts = len(approved_posts)
    logger.info(
        "Found %d approved posts (%d existing comment_ids indexed).",
        total_posts,
        len(seen_comment_ids),
    )

    for idx, row in enumerate(approved_posts.itertuples(index=False), start=1):
        raw_post_id = getattr(row, "post_id", None)
        if pd.isna(raw_post_id) or not str(raw_post_id).strip():
            logger.warning("Skipping post row %d due to missing post_id.", idx)
            continue

        post_id = str(raw_post_id).strip()
        subreddit = str(getattr(row, "subreddit", "") or "").strip()
        country = str(getattr(row, "country", "") or "").strip()
        post_num_comments = int(getattr(row, "num_comments", 0) or 0)

        if post_id in completed_today:
            skipped_posts += 1
            logger.debug("Checkpoint skip for post %s [%d/%d].", post_id, idx, total_posts)
            continue

        watermark = cp.get_entry("post_comment_watermarks", "global", post_id)
        if watermark is not None and int(watermark.get("num_comments", -1)) >= post_num_comments:
            skipped_posts += 1
            cp.mark_completed(
                "bronze_comments",
                date_str,
                post_id,
                metadata={"skipped_unchanged": True},
            )
            logger.debug(
                "Watermark skip for unchanged post %s (num_comments=%d).",
                post_id,
                post_num_comments,
            )
            continue

        def _fetch_post_comments(pid: str = post_id) -> list[Any]:
            submission = reddit.submission(id=pid)
            submission.comments.replace_more(limit=settings.praw_replace_more_limit)
            return list(submission.comments.list())

        try:
            raw_comments = call_with_retry(
                _fetch_post_comments,
                logger=logger,
                operation_name=f"scrape_comments(post={post_id})",
                max_retries=settings.max_retries,
                base_delay=settings.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            logger.error("Failed fetching comments for post %s: %s", post_id, exc)
            continue

        new_for_post = 0
        for comment in raw_comments:
            extracted = extract_raw_comment(
                comment,
                post_id=post_id,
                subreddit=subreddit,
                country=country,
                ingested_at_utc=reference_now,
            )
            if extracted is None:
                continue
            cid = extracted["comment_id"]
            if cid in seen_comment_ids or cid in batch_seen_ids:
                continue
            batch_seen_ids.add(cid)
            batch_rows.append(extracted)
            new_for_post += 1

        batch_posts.append((post_id, post_num_comments))
        logger.info(
            "Scraped %d new comments for post %s (r/%s) [%d/%d].",
            new_for_post,
            post_id,
            subreddit,
            idx,
            total_posts,
        )

        if len(batch_posts) >= settings.checkpoint_batch_size:
            _flush_batch()

    _flush_batch()

    result_df = (
        pd.DataFrame(all_new_rows) if all_new_rows else empty_dataframe(BRONZE_COMMENTS_SCHEMA)
    )
    logger.info(
        "Bronze comment scrape complete: %d new comments, %d skipped posts.",
        len(result_df),
        skipped_posts,
    )
    return result_df, skipped_posts


def main(
    posts_scraped: pd.DataFrame,
    logger: logging.Logger | None = None,
    reddit: Any = None,
    comment_limit: int | None = None,
) -> pd.DataFrame:
    if logger is None:
        logger = setup_logger()
    if reddit is None:
        reddit = connect_reddit(logger)

    settings = Settings.from_ini()
    if comment_limit is not None:
        settings = Settings(
            **{
                **settings.__dict__,
                "comment_link_limit": comment_limit,
            }
        )

    paths = DataPaths.from_root(settings.data_dir)
    paths.ensure_dirs()
    comments_df, _ = scrape_comments_bronze(
        posts_scraped,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
    )
    return comments_df
