from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable

from prawcore.exceptions import (
    RequestException,
    ResponseException,
    ServerError,
    TooManyRequests,
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRY_HEADERS: tuple[str, ...] = ("retry-after", "x-ratelimit-reset")


def extract_retry_after(exc: BaseException) -> float | None:
    """Extract a positive Retry-After / sleep_time hint in seconds from a Reddit error."""
    sleep_time = getattr(exc, "sleep_time", None)
    if isinstance(sleep_time, (int, float)) and sleep_time > 0:
        return float(sleep_time)

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "items"):
        return None

    lowered = {str(k).lower(): v for k, v in headers.items()}
    for key in _RETRY_HEADERS:
        raw_val = lowered.get(key)
        if raw_val is None:
            continue
        try:
            parsed = float(raw_val)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed

    return None


def is_retryable_reddit_error(exc: BaseException) -> bool:
    """Return True only for transient Reddit / HTTP errors worth retrying."""
    if isinstance(exc, (TooManyRequests, ServerError, RequestException)):
        return True
    if isinstance(exc, ResponseException):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        return status_code in RETRYABLE_STATUS_CODES
    return False


def call_with_retry[T](
    fn: Callable[[], T],
    *,
    logger: logging.Logger,
    operation_name: str,
    max_retries: int = 4,
    base_delay: float = 5.0,
    max_delay: float = 300.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> T:
    """Invoke a callable with Retry-After-aware exponential backoff and jitter."""
    jitter = jitter_fn if jitter_fn is not None else (lambda: random.uniform(0.0, 1.0))

    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not is_retryable_reddit_error(exc) or attempt >= max_retries:
                raise

            retry_after = extract_retry_after(exc)
            raw_delay = retry_after if retry_after is not None else (base_delay * (2**attempt))
            delay = min(max_delay, raw_delay) + max(0.0, jitter())

            logger.warning(
                "Transient Reddit API error during %s (attempt %d/%d): %s. Sleeping %.2fs...",
                operation_name,
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            sleep_fn(delay)

    raise RuntimeError(f"Exhausted retry loop unexpectedly for {operation_name}")
