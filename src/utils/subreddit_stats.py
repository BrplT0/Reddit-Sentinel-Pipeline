from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from prawcore.exceptions import Forbidden, NotFound, Redirect

from src.core.retry import call_with_retry
from src.core.timeutils import from_unix_utc, utc_now


def count_comments(
    sub: Any,
    logger: logging.Logger,
    comment_approve_point: int,
    comment_max_days: int,
    *,
    now_utc: datetime | None = None,
    max_retries: int = 4,
    retry_base_seconds: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Count recent comments in a subreddit up to the approval threshold."""
    reference_now = now_utc or utc_now()
    cutoff_utc = reference_now - timedelta(days=comment_max_days)
    sub_name = getattr(sub, "display_name", "unknown")

    def _count_once() -> int:
        total = 0
        for submission in sub.new(limit=None):
            created = from_unix_utc(submission.created_utc)
            if created < cutoff_utc:
                break
            total += int(getattr(submission, "num_comments", 0) or 0)
            if total >= comment_approve_point:
                return comment_approve_point
        return total

    try:
        return call_with_retry(
            _count_once,
            logger=logger,
            operation_name=f"count_comments(r/{sub_name})",
            max_retries=max_retries,
            base_delay=retry_base_seconds,
            sleep_fn=sleep_fn,
        )
    except (Redirect, NotFound, Forbidden):
        logger.info("Subreddit r/%s inaccessible while counting comments.", sub_name)
        return 0
    except Exception as exc:
        logger.warning("Error counting comments for r/%s: %s", sub_name, exc)
        return 0
