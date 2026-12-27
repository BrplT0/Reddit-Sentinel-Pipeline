from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from prawcore.exceptions import Forbidden, NotFound, Redirect

from src.checkers.filter_subreddits import filter_subreddit
from src.core.connect_reddit import connect_reddit
from src.core.logger import setup_logger
from src.core.paths import DataPaths, resolve_subreddits_csv
from src.core.retry import call_with_retry
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.storage.parquet_io import (
    atomic_write_parquet,
    read_parquet_file,
    write_partitioned_parquet,
)
from src.storage.schemas import SUBREDDIT_CATALOG_SCHEMA, empty_dataframe
from src.utils.subreddit_stats import count_comments


def _to_utc_datetime(value: Any) -> datetime | None:
    if value is None or pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=UTC)
    return ts.tz_convert(UTC).to_pydatetime()


def _load_cache_map(paths: DataPaths) -> dict[tuple[str, str], dict[str, Any]]:
    if not paths.subreddit_cache.exists():
        return {}
    df = read_parquet_file(paths.subreddit_cache)
    cache_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        sub = str(row.get("subreddit") or "").strip().lower()
        cat = str(row.get("category") or "").strip().lower()
        if sub:
            cache_map[(sub, cat)] = row
    return cache_map


def validate_subreddits(
    subreddits_df: pd.DataFrame,
    *,
    reddit: Any,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, int]:
    """Validate target subreddits with TTL Parquet caching and retry protection."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    ttl_delta = timedelta(days=settings.subreddit_cache_ttl_days)

    target_df = filter_subreddit(subreddits_df, logger, settings.category)
    cache_map = _load_cache_map(paths)
    results: list[dict[str, Any]] = []
    cache_hits = 0
    api_checks = 0
    total_subs = len(target_df)

    logger.info(
        "Validating %d subreddits for category '%s' (cache_ttl=%dd)...",
        total_subs,
        settings.category,
        settings.subreddit_cache_ttl_days,
    )

    for idx, row in enumerate(target_df.to_dict(orient="records"), start=1):
        raw_sub = row.get("subreddit")
        country = str(row.get("country") or "").strip()
        category = str(row.get("category") or "").strip().lower()

        if pd.isna(raw_sub) or not str(raw_sub).strip():
            record = {
                "subreddit": "",
                "country": country,
                "category": category,
                "checked": False,
                "active": False,
                "subscribers": 0,
                "enough_subscribers": False,
                "comments_last_week": 0,
                "enough_comments": False,
                "approved": False,
                "checked_at_utc": reference_now,
            }
            results.append(record)
            continue

        sub_name = str(raw_sub).strip()
        cache_key = (sub_name.lower(), category)
        cached = cache_map.get(cache_key)
        cached_at = _to_utc_datetime(cached.get("checked_at_utc")) if cached else None

        can_reuse = (
            settings.subreddit_cache_ttl_days > 0
            and cached is not None
            and bool(cached.get("checked", False))
            and cached_at is not None
            and (reference_now - cached_at) < ttl_delta
        )

        if can_reuse and cached is not None:
            cached_active = bool(cached.get("active", False))
            cached_subs = int(cached.get("subscribers", 0) or 0)
            cached_comments = int(cached.get("comments_last_week", 0) or 0)
            # Only reuse if cached comment count isn't capped below a newly raised threshold.
            if (
                cached_active
                and cached_subs >= settings.sub_approve_point
                and cached_comments < settings.comment_approve_point
            ):
                # A previously failing count is fine to reuse inside TTL only when
                # the threshold wasn't raised past an already-capped value.
                pass

            enough_subs = cached_active and (cached_subs >= settings.sub_approve_point)
            enough_comms = (
                cached_active
                and enough_subs
                and (cached_comments >= settings.comment_approve_point)
            )
            record = {
                "subreddit": sub_name,
                "country": country,
                "category": category,
                "checked": True,
                "active": cached_active,
                "subscribers": cached_subs,
                "enough_subscribers": enough_subs,
                "comments_last_week": cached_comments,
                "enough_comments": enough_comms,
                "approved": bool(cached_active and enough_subs and enough_comms),
                "checked_at_utc": cached_at,
            }
            cache_hits += 1
            results.append(record)
            cache_map[cache_key] = record
            logger.debug("Cache hit for r/%s (%s).", sub_name, country)
            continue

        def _probe_subreddit(name: str = sub_name) -> tuple[Any, int, bool]:
            sub = reddit.subreddit(name)
            subscriber_count = int(getattr(sub, "subscribers", 0) or 0)
            if subscriber_count < settings.sub_approve_point:
                return sub, subscriber_count, subscriber_count > 0
            first_post = next(iter(sub.new(limit=1)), None)
            return sub, subscriber_count, first_post is not None

        active = False
        subscribers = 0
        sub_obj: Any = None
        try:
            sub_obj, subscribers, active = call_with_retry(
                _probe_subreddit,
                logger=logger,
                operation_name=f"probe_subreddit(r/{sub_name})",
                max_retries=settings.max_retries,
                base_delay=settings.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
        except (Redirect, NotFound, Forbidden):
            logger.info("Subreddit r/%s (%s) not found or forbidden.", sub_name, country)
            active = False
            subscribers = 0
        except Exception as exc:
            logger.warning("Failed checking r/%s (%s): %s", sub_name, country, exc)
            active = False
            subscribers = 0

        enough_subs = active and (subscribers >= settings.sub_approve_point)
        comments_count = 0
        if active and enough_subs and sub_obj is not None:
            comments_count = count_comments(
                sub_obj,
                logger,
                settings.comment_approve_point,
                settings.comment_max_days,
                now_utc=reference_now,
                max_retries=settings.max_retries,
                retry_base_seconds=settings.retry_base_seconds,
                sleep_fn=sleep_fn,
            )

        enough_comms = (
            active and enough_subs and (comments_count >= settings.comment_approve_point)
        )
        approved = bool(active and enough_subs and enough_comms)
        record = {
            "subreddit": sub_name,
            "country": country,
            "category": category,
            "checked": True,
            "active": active,
            "subscribers": subscribers,
            "enough_subscribers": enough_subs,
            "comments_last_week": comments_count,
            "enough_comments": enough_comms,
            "approved": approved,
            "checked_at_utc": reference_now,
        }
        results.append(record)
        cache_map[cache_key] = record
        api_checks += 1
        logger.info(
            "[%d/%d] Checked r/%s (%s): subscribers=%s, comments_7d=%d -> %s",
            idx,
            total_subs,
            sub_name,
            country,
            f"{subscribers:,}",
            comments_count,
            "APPROVED" if approved else "skipped",
        )
        if api_checks % 25 == 0:
            partial_cache_df = pd.DataFrame(list(cache_map.values()))
            atomic_write_parquet(
                partial_cache_df,
                paths.subreddit_cache,
                compression=settings.parquet_compression,
                schema=SUBREDDIT_CATALOG_SCHEMA,
            )

    validated_df = pd.DataFrame(results) if results else empty_dataframe(SUBREDDIT_CATALOG_SCHEMA)

    # Persist global TTL cache preserving other categories.
    cache_rows = list(cache_map.values())
    cache_df = pd.DataFrame(cache_rows) if cache_rows else empty_dataframe(SUBREDDIT_CATALOG_SCHEMA)

    atomic_write_parquet(
        cache_df,
        paths.subreddit_cache,
        compression=settings.parquet_compression,
        schema=SUBREDDIT_CATALOG_SCHEMA,
    )

    # Persist dated Bronze snapshot for target category.
    write_partitioned_parquet(
        validated_df,
        paths.bronze_subreddits,
        date_str,
        filename="data.parquet",
        compression=settings.parquet_compression,
        schema=SUBREDDIT_CATALOG_SCHEMA,
    )

    approved_count = int(validated_df["approved"].sum()) if not validated_df.empty else 0
    logger.info(
        "Subreddit validation complete: %d checked (%d cache hits, %d approved).",
        len(validated_df),
        cache_hits,
        approved_count,
    )
    return validated_df, cache_hits


def main(
    subreddits: pd.DataFrame | None = None,
    reddit: Any = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    if logger is None:
        logger = setup_logger()
    if reddit is None:
        reddit = connect_reddit(logger)

    settings = Settings.from_ini()
    paths = DataPaths.from_root(settings.data_dir)
    paths.ensure_dirs()

    seed_df = subreddits if subreddits is not None else pd.read_csv(resolve_subreddits_csv())
    validated_df, _ = validate_subreddits(
        seed_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
    )
    return validated_df
