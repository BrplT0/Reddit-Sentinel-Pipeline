from __future__ import annotations

import logging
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
from src.pipeline.silver import (
    ColabExportSummary,
    SilverScoreSummary,
    SilverSummary,
    export_colab_delta_stage,
    import_colab_scored_stage,
    run_silver_stage,
)

VALID_STAGES: tuple[str, ...] = (
    "all",
    "bronze",
    "silver",
    "gold",
    "colab-export",
    "colab-import",
)


@dataclass(frozen=True)
class PipelineRunResult:
    """Result summary returned by the Medallion pipeline runner."""

    stage: str
    run_date: str
    bronze: BronzeSummary | None = None
    silver: SilverSummary | None = None
    gold: GoldSummary | None = None
    colab_export: ColabExportSummary | None = None
    colab_import: SilverScoreSummary | None = None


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
    scored_parquet_path: str | Path | None = None,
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

    bronze_summary: BronzeSummary | None = None
    silver_summary: SilverSummary | None = None
    gold_summary: GoldSummary | None = None
    colab_export_summary: ColabExportSummary | None = None
    colab_import_summary: SilverScoreSummary | None = None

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

    if normalized_stage == "colab-export":
        colab_export_summary = export_colab_delta_stage(
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            run_date=effective_date,
            now_utc=reference_now,
        )

    if normalized_stage == "colab-import":
        input_path = Path(scored_parquet_path) if scored_parquet_path is not None else None
        colab_import_summary = import_colab_scored_stage(
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            input_path=input_path,
            run_date=effective_date,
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
        )

    if normalized_stage in ("all", "gold", "colab-import"):
        gold_summary = run_gold_stage(
            logger=resolved_logger,
            settings=resolved_settings,
            paths=resolved_paths,
            run_date=effective_date,
            now_utc=reference_now,
        )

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
        colab_export=colab_export_summary,
        colab_import=colab_import_summary,
    )
