from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from datetime import UTC, datetime, timedelta

from src.core.logger import setup_logger
from src.pipeline.runner import run_pipeline


def compute_seconds_until_next_run(
    now: datetime,
    *,
    target_weekday: int = 1,
    target_hour: int = 2,
    target_minute: int = 0,
) -> float:
    """Compute seconds from now until the next matching weekly weekday/hour/minute."""
    if not 0 <= target_weekday <= 6:
        raise ValueError("target_weekday must be in [0, 6] (0=Monday, 6=Sunday).")
    if not 0 <= target_hour <= 23:
        raise ValueError("target_hour must be in [0, 23].")
    if not 0 <= target_minute <= 59:
        raise ValueError("target_minute must be in [0, 59].")

    current = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
    days_ahead = (target_weekday - current.weekday()) % 7
    candidate = current.replace(
        hour=target_hour,
        minute=target_minute,
        second=0,
        microsecond=0,
    ) + timedelta(days=days_ahead)

    if candidate <= current:
        candidate += timedelta(days=7)

    return max(0.0, (candidate - current).total_seconds())


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _run_once(logger: logging.Logger) -> None:
    try:
        run_pipeline(stage="all", logger=logger)
    except Exception:
        logger.exception("Scheduled pipeline run failed; scheduler remains active.")


def main() -> int:
    logger = setup_logger()
    stop_event = threading.Event()

    def _handle_stop(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; stopping scheduler gracefully.", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    interval_raw = os.environ.get("SCHEDULER_INTERVAL_SECONDS", "").strip()
    interval_seconds = float(interval_raw) if interval_raw else None
    target_weekday = int(os.environ.get("SCHEDULER_WEEKDAY", "1"))
    target_hour = int(os.environ.get("SCHEDULER_HOUR", "2"))
    target_minute = int(os.environ.get("SCHEDULER_MINUTE", "0"))
    run_on_startup = _parse_bool_env("SCHEDULER_RUN_ON_STARTUP", default=False)

    if interval_seconds is not None:
        if interval_seconds <= 0:
            raise ValueError("SCHEDULER_INTERVAL_SECONDS must be > 0.")
        logger.info("Scheduler started with fixed interval %.0fs.", interval_seconds)
    else:
        logger.info(
            "Scheduler started for weekly run (weekday=%d, %02d:%02d local/TZ).",
            target_weekday,
            target_hour,
            target_minute,
        )

    if run_on_startup and not stop_event.is_set():
        logger.info("SCHEDULER_RUN_ON_STARTUP is enabled; running pipeline immediately.")
        _run_once(logger)

    while not stop_event.is_set():
        if interval_seconds is not None:
            wait_seconds = interval_seconds
        else:
            now_local = datetime.now().astimezone()
            wait_seconds = compute_seconds_until_next_run(
                now_local,
                target_weekday=target_weekday,
                target_hour=target_hour,
                target_minute=target_minute,
            )

        logger.info("Next scheduled pipeline run in %.1f seconds.", wait_seconds)
        if stop_event.wait(timeout=wait_seconds):
            break

        _run_once(logger)

    logger.info("Scheduler stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
