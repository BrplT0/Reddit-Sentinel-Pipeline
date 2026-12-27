from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.analyzers.sentiment_analyzer import torch_available
from src.core.connect_reddit import connect_reddit
from src.core.logger import setup_logger
from src.core.paths import DataPaths
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.pipeline.bronze import BronzeSummary, run_bronze_stage
from src.pipeline.gold import GoldSummary, run_gold_stage
from src.pipeline.silver import SilverSummary, run_silver_stage

VALID_STAGES: tuple[str, ...] = ("all", "bronze", "silver", "gold")


@dataclass(frozen=True)
class PipelineRunResult:
    """Result summary returned by the Medallion pipeline runner."""

    stage: str
    run_date: str
    bronze: BronzeSummary | None = None
    silver: SilverSummary | None = None
    gold: GoldSummary | None = None
    elapsed_seconds: float = 0.0


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as 'Xm YYs' (e.g. '14m 05.2s')."""
    safe = max(0.0, float(seconds))
    minutes = int(safe // 60)
    rem = safe - (minutes * 60)
    return f"{minutes}m {rem:04.1f}s"


def validate_run_date(date_str: str) -> str:
    """Validate that date_str strictly matches YYYY-MM-DD."""
    cleaned = date_str.strip()
    if len(cleaned) != 10:
        raise ValueError(f"Invalid --date '{date_str}'. Expected YYYY-MM-DD format.")
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid --date '{date_str}'. Expected YYYY-MM-DD format.") from exc
    return cleaned


def run_pipeline(
    *,
    stage: str = "all",
    run_date: str | None = None,
    config_path: str | Path | None = None,
    settings: Settings | None = None,
    paths: DataPaths | None = None,
    logger: logging.Logger | None = None,
    reddit: Any | None = None,
    subreddits_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
    torch_available_fn: Callable[[], bool] = torch_available,
    local_scorer_fn: Callable[..., pd.DataFrame] | None = None,
    automator_factory: Callable[[], Any] | None = None,
    modal_automator_factory: Callable[[], Any] | None = None,
) -> PipelineRunResult:
    """Execute one or all Medallion pipeline stages (bronze, silver, gold)."""
    normalized_stage = stage.strip().lower()
    if normalized_stage not in VALID_STAGES:
        raise ValueError(
            f"Invalid stage '{stage}'. Must be one of {', '.join(VALID_STAGES)}."
        )

    reference_now = now_utc or utc_now()
    effective_date = (
        validate_run_date(run_date)
        if run_date is not None
        else reference_now.strftime("%Y-%m-%d")
    )

    resolved_settings = settings or Settings.from_ini(config_path)
    resolved_paths = paths or DataPaths.from_root(resolved_settings.data_dir)
    resolved_logger = logger or setup_logger(resolved_paths.logs_dir)
    resolved_paths.ensure_dirs()

    resolved_logger.info(
        "Pipeline started [stage=%s, date=%s, data_dir=%s].",
        normalized_stage,
        effective_date,
        resolved_paths.base_dir,
    )
    run_t0 = time.perf_counter()

    bronze_summary: BronzeSummary | None = None
    silver_summary: SilverSummary | None = None
    gold_summary: GoldSummary | None = None

    if normalized_stage in ("all", "bronze"):
        reddit_client = reddit if reddit is not None else connect_reddit(resolved_logger)
        bronze_summary = run_bronze_stage(
            reddit=reddit_client,
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            run_date=effective_date,
            subreddits_df=subreddits_df,
            now_utc=reference_now,
        )

    if normalized_stage in ("all", "silver"):
        silver_summary = run_silver_stage(
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            run_date=effective_date,
            now_utc=reference_now,
            torch_available_fn=torch_available_fn,
            local_scorer_fn=local_scorer_fn,
            automator_factory=automator_factory,
            modal_automator_factory=modal_automator_factory,
        )

    if normalized_stage in ("all", "gold"):
        gold_summary = run_gold_stage(
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            run_date=effective_date,
            now_utc=reference_now,
        )

    total_elapsed = time.perf_counter() - run_t0
    lines = [
        "=" * 64,
        f"PIPELINE EXECUTION SUMMARY [stage={normalized_stage}, date={effective_date}]",
        "-" * 64,
    ]
    if bronze_summary is not None:
        lines.extend(
            [
                f"[Bronze] Subreddit Validation : "
                f"{format_duration(bronze_summary.validation_seconds):>10}  "
                f"({bronze_summary.approved_subreddits:,} approved, "
                f"{bronze_summary.cached_subreddits:,} cached)",
                f"[Bronze] Post Scraping        : "
                f"{format_duration(bronze_summary.posts_seconds):>10}  "
                f"({bronze_summary.posts_scraped:,} posts, "
                f"{bronze_summary.approved_posts:,} approved)",
                f"[Bronze] Comment Scraping     : "
                f"{format_duration(bronze_summary.comments_seconds):>10}  "
                f"({bronze_summary.new_comments:,} new comments, "
                f"{bronze_summary.skipped_posts:,} skipped posts)",
                f"[Bronze] Total                : "
                f"{format_duration(bronze_summary.elapsed_seconds):>10}",
            ]
        )
    if silver_summary is not None:
        lines.extend(
            [
                f"[Silver] Clean & DQ Filter    : "
                f"{format_duration(silver_summary.clean.elapsed_seconds):>10}  "
                f"({silver_summary.clean.valid_clean_rows:,} valid, "
                f"{silver_summary.clean.quarantined_rows:,} quarantined)",
                f"[Silver] Sentiment Scoring    : "
                f"{format_duration(silver_summary.score.elapsed_seconds):>10}  "
                f"({silver_summary.score.valid_scored_rows:,} scored via "
                f"{silver_summary.score.backend_used})",
                f"[Silver] Total                : "
                f"{format_duration(silver_summary.elapsed_seconds):>10}",
            ]
        )
    if gold_summary is not None:
        lines.append(
            f"[Gold]   DuckDB Aggregation   : "
            f"{format_duration(gold_summary.elapsed_seconds):>10}  "
            f"({gold_summary.scored_comments_input:,} comments -> "
            f"{gold_summary.country_snapshot_rows:,} countries)"
        )
    lines.extend(
        [
            "-" * 64,
            f"TOTAL PIPELINE DURATION       : {format_duration(total_elapsed):>10}",
            "=" * 64,
        ]
    )
    resolved_logger.info("\n%s", "\n".join(lines))
    resolved_logger.info(
        "Pipeline finished successfully [stage=%s, date=%s].",
        normalized_stage,
        effective_date,
    )
    return PipelineRunResult(
        stage=normalized_stage,
        run_date=effective_date,
        bronze=bronze_summary,
        silver=silver_summary,
        gold=gold_summary,
        elapsed_seconds=total_elapsed,
    )
