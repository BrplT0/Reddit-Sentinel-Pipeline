from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import pandas as pd

from src.analyzers.kaggle_kernel_template import (
    DELTA_INPUT_FILENAME,
    SCORED_OUTPUT_FILENAME,
)
from src.analyzers.sentiment_analyzer import (
    normalize_sentiment_outputs,
    score_comments_local,
    torch_available,
)
from src.core.paths import DataPaths
from src.core.settings import Settings
from src.core.timeutils import utc_now
from src.quality.validators import validate_silver_clean, validate_silver_scored
from src.storage.duckdb_store import parquet_glob
from src.storage.parquet_io import (
    atomic_write_parquet,
    read_parquet_file,
    write_partitioned_parquet,
)
from src.storage.schemas import (
    SILVER_COMMENTS_CLEAN_SCHEMA,
    SILVER_COMMENTS_SCORED_SCHEMA,
    SILVER_QUARANTINE_SCHEMA,
    empty_dataframe,
)
from src.utils.kaggle_automator import KaggleAutomator


@dataclass(frozen=True)
class SilverCleanSummary:
    """Summary metrics produced by the Silver clean & DQ stage."""

    run_date: str
    bronze_candidates: int
    valid_clean_rows: int
    quarantined_rows: int
    clean_parquet_path: Path | None
    quarantine_parquet_path: Path | None


@dataclass(frozen=True)
class SilverScoreSummary:
    """Summary metrics produced by the Silver incremental sentiment scoring stage."""

    run_date: str
    delta_candidates: int
    backend_used: str
    valid_scored_rows: int
    quarantined_rows: int
    scored_parquet_path: Path | None
    quarantine_parquet_path: Path | None


@dataclass(frozen=True)
class SilverSummary:
    """Combined summary for Silver clean + score execution."""

    run_date: str
    clean: SilverCleanSummary
    score: SilverScoreSummary


@dataclass(frozen=True)
class ColabExportSummary:
    """Summary metrics produced by exporting unscored Silver delta rows for Google Colab."""

    run_date: str
    clean: SilverCleanSummary
    delta_rows: int
    delta_parquet_path: Path | None


def _query_bronze_candidates(
    *,
    bronze_glob: str,
    clean_glob: str | None,
    quarantine_glob: str | None,
    run_date: str,
) -> pd.DataFrame:
    params: list[Any] = [bronze_glob]
    cte_parts = [
        """
        bronze_dedup AS (
            SELECT
                comment_id,
                post_id,
                parent_id,
                subreddit,
                country,
                author,
                body_raw,
                CAST(score AS BIGINT) AS comment_score,
                is_submitter,
                created_utc,
                ingested_at_utc
            FROM read_parquet(?, hive_partitioning=true, union_by_name=true)
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY CASE
                    WHEN comment_id IS NULL OR TRIM(CAST(comment_id AS VARCHAR)) = ''
                    THEN uuid()::VARCHAR
                    ELSE CAST(comment_id AS VARCHAR)
                END
                ORDER BY ingested_at_utc DESC NULLS LAST
            ) = 1
        )
        """
    ]

    prior_queries: list[str] = []
    if clean_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE comment_id IS NOT NULL "
            "AND TRIM(CAST(comment_id AS VARCHAR)) <> '' "
            "AND CAST(date AS VARCHAR) <> ?"
        )
        params.extend([clean_glob, run_date])

    if quarantine_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE stage = 'silver_clean' "
            "AND comment_id IS NOT NULL "
            "AND TRIM(CAST(comment_id AS VARCHAR)) <> '' "
            "AND CAST(date AS VARCHAR) <> ?"
        )
        params.extend([quarantine_glob, run_date])

    if prior_queries:
        union_sql = "\nUNION\n".join(prior_queries)
        cte_parts.append(f"already_processed AS (\n{union_sql}\n)")
        select_sql = """
            SELECT b.*
            FROM bronze_dedup b
            ANTI JOIN already_processed p
                ON b.comment_id IS NOT NULL
                AND TRIM(CAST(b.comment_id AS VARCHAR)) <> ''
                AND CAST(b.comment_id AS VARCHAR) = p.comment_id
            ORDER BY b.created_utc ASC NULLS LAST, b.comment_id ASC NULLS LAST
        """
    else:
        select_sql = """
            SELECT *
            FROM bronze_dedup
            ORDER BY created_utc ASC NULLS LAST, comment_id ASC NULLS LAST
        """

    sql = f"WITH {', '.join(cte_parts)}\n{select_sql}"

    con = duckdb.connect(":memory:")
    try:
        return con.execute(sql, params).df()
    finally:
        con.close()


def run_silver_clean_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
) -> SilverCleanSummary:
    """Clean, deduplicate, and DQ-validate incremental Bronze comments into Silver."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    bronze_glob = parquet_glob(paths.bronze_comments)
    if bronze_glob is None:
        logger.info(
            "No Bronze comments found at %s; skipping Silver clean stage.",
            paths.bronze_comments,
        )
        return SilverCleanSummary(
            run_date=date_str,
            bronze_candidates=0,
            valid_clean_rows=0,
            quarantined_rows=0,
            clean_parquet_path=None,
            quarantine_parquet_path=None,
        )

    clean_glob = parquet_glob(paths.silver_comments_clean)
    quarantine_glob = parquet_glob(paths.silver_quarantine)

    candidates_df = _query_bronze_candidates(
        bronze_glob=bronze_glob,
        clean_glob=clean_glob,
        quarantine_glob=quarantine_glob,
        run_date=date_str,
    )

    valid_df, quarantine_df = validate_silver_clean(
        candidates_df,
        min_comment_length=settings.min_comment_length,
        run_ts=reference_now,
    )

    clean_target = paths.silver_comments_clean / f"date={date_str}" / "data.parquet"
    if not valid_df.empty:
        clean_path: Path | None = write_partitioned_parquet(
            valid_df,
            paths.silver_comments_clean,
            date_str,
            filename="data.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_COMMENTS_CLEAN_SCHEMA,
        )
    else:
        clean_target.unlink(missing_ok=True)
        clean_path = None

    quarantine_target = paths.silver_quarantine / f"date={date_str}" / "clean_rejected.parquet"
    if not quarantine_df.empty:
        quarantine_path: Path | None = write_partitioned_parquet(
            quarantine_df,
            paths.silver_quarantine,
            date_str,
            filename="clean_rejected.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_QUARANTINE_SCHEMA,
        )
    else:
        quarantine_target.unlink(missing_ok=True)
        quarantine_path = None

    summary = SilverCleanSummary(
        run_date=date_str,
        bronze_candidates=len(candidates_df),
        valid_clean_rows=len(valid_df),
        quarantined_rows=len(quarantine_df),
        clean_parquet_path=clean_path,
        quarantine_parquet_path=quarantine_path,
    )
    logger.info(
        "Silver clean stage complete [%s]: candidates=%d, valid=%d, quarantined=%d.",
        summary.run_date,
        summary.bronze_candidates,
        summary.valid_clean_rows,
        summary.quarantined_rows,
    )
    return summary


def _query_unscored_clean_delta(paths: DataPaths) -> pd.DataFrame:
    clean_glob = parquet_glob(paths.silver_comments_clean)
    if clean_glob is None:
        return empty_dataframe(SILVER_COMMENTS_CLEAN_SCHEMA)

    scored_glob = parquet_glob(paths.silver_comments_scored)
    quarantine_glob = parquet_glob(paths.silver_quarantine)

    params: list[Any] = [clean_glob]
    cte_parts = [
        """
        clean_dedup AS (
            SELECT
                comment_id,
                post_id,
                parent_id,
                subreddit,
                country,
                author,
                body_raw,
                body_clean,
                comment_score,
                is_submitter,
                created_utc,
                comment_date,
                cleaned_at_utc
            FROM read_parquet(?, hive_partitioning=true, union_by_name=true)
            WHERE comment_id IS NOT NULL AND TRIM(CAST(comment_id AS VARCHAR)) <> ''
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY CAST(comment_id AS VARCHAR)
                ORDER BY cleaned_at_utc DESC NULLS LAST
            ) = 1
        )
        """
    ]

    prior_queries: list[str] = []
    if scored_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE comment_id IS NOT NULL AND TRIM(CAST(comment_id AS VARCHAR)) <> ''"
        )
        params.append(scored_glob)

    if quarantine_glob is not None:
        prior_queries.append(
            "SELECT DISTINCT CAST(comment_id AS VARCHAR) AS comment_id "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "WHERE stage = 'silver_scored' "
            "AND comment_id IS NOT NULL AND TRIM(CAST(comment_id AS VARCHAR)) <> ''"
        )
        params.append(quarantine_glob)

    if prior_queries:
        union_sql = "\nUNION\n".join(prior_queries)
        cte_parts.append(f"already_scored AS (\n{union_sql}\n)")
        select_sql = """
            SELECT c.*
            FROM clean_dedup c
            ANTI JOIN already_scored s
                ON CAST(c.comment_id AS VARCHAR) = s.comment_id
            ORDER BY c.created_utc ASC NULLS LAST, c.comment_id ASC
        """
    else:
        select_sql = """
            SELECT *
            FROM clean_dedup
            ORDER BY created_utc ASC NULLS LAST, comment_id ASC
        """

    sql = f"WITH {', '.join(cte_parts)}\n{select_sql}"
    con = duckdb.connect(":memory:")
    try:
        return con.execute(sql, params).df()
    finally:
        con.close()


def _merge_predictions_with_clean_delta(
    delta_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    *,
    model_id: str,
) -> pd.DataFrame:
    pred_cols = [
        "comment_id",
        "sentiment_label",
        "sentiment_score",
        "polarity",
        "weighted_sentiment",
        "model_name",
    ]

    if predictions_df.empty:
        preds = pd.DataFrame(columns=pred_cols)
    else:
        preds = predictions_df.copy()
        if "polarity" not in preds.columns or "weighted_sentiment" not in preds.columns:
            raw_col = "label" if "label" in preds.columns else "sentiment_label"
            score_col = "score" if "score" in preds.columns else "sentiment_score"
            raw_items = [
                {"label": lbl, "score": sc}
                for lbl, sc in zip(
                    preds[raw_col].tolist(),
                    preds[score_col].tolist(),
                    strict=True,
                )
            ]
            norm = normalize_sentiment_outputs(raw_items, model_id_or_name=model_id)
            for col in ("sentiment_label", "sentiment_score", "polarity", "weighted_sentiment"):
                preds[col] = norm[col].tolist()
        if "model_name" not in preds.columns:
            preds["model_name"] = model_id
        preds["comment_id"] = preds["comment_id"].astype(str)
        preds = preds[pred_cols].drop_duplicates(subset=["comment_id"], keep="first")

    base = delta_df.copy()
    base["comment_id"] = base["comment_id"].astype(str)
    merged = base.merge(preds, on="comment_id", how="left")

    merged["sentiment_label"] = merged["sentiment_label"].fillna("ERROR")
    merged["sentiment_score"] = merged["sentiment_score"].fillna(0.0)
    merged["polarity"] = merged["polarity"].fillna(0.0)
    merged["weighted_sentiment"] = merged["weighted_sentiment"].fillna(0.0)
    merged["model_name"] = merged["model_name"].fillna(model_id)
    return merged


def run_silver_score_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    torch_available_fn: Callable[[], bool] = torch_available,
    local_scorer_fn: Callable[..., pd.DataFrame] | None = None,
    automator_factory: Callable[[], Any] | None = None,
) -> SilverScoreSummary:
    """Incrementally score unscored Silver clean comments and quarantine invalid results."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    delta_df = _query_unscored_clean_delta(paths)
    if delta_df.empty:
        logger.info("No unscored Silver clean comments found; skipping scoring stage.")
        return SilverScoreSummary(
            run_date=date_str,
            delta_candidates=0,
            backend_used="noop",
            valid_scored_rows=0,
            quarantined_rows=0,
            scored_parquet_path=None,
            quarantine_parquet_path=None,
        )

    delta_count = len(delta_df)
    if settings.device_type == "cpu":
        backend = "cpu"
    elif settings.device_type == "gpu":
        backend = "gpu"
    elif delta_count < settings.kaggle_min_rows_fallback_cpu and torch_available_fn():
        backend = "cpu_fallback"
        logger.info(
            "Delta rows (%d) < min_rows_fallback_cpu (%d) and torch is available; "
            "falling back to local CPU with model '%s'.",
            delta_count,
            settings.kaggle_min_rows_fallback_cpu,
            settings.hf_model_id,
        )
    else:
        backend = "kaggle"
        if delta_count < settings.kaggle_min_rows_fallback_cpu:
            logger.info(
                "Delta rows (%d) < min_rows_fallback_cpu (%d) but torch is unavailable; "
                "using Kaggle GPU.",
                delta_count,
                settings.kaggle_min_rows_fallback_cpu,
            )

    delta_payload = delta_df[["comment_id", "body_clean"]].copy()
    if backend in ("cpu", "gpu", "cpu_fallback"):
        scorer = local_scorer_fn or score_comments_local
        predictions_df = scorer(
            delta_payload,
            settings=settings,
            logger=logger,
            device_override=("gpu" if backend == "gpu" else "cpu"),
        )
    else:
        automator = (
            automator_factory()
            if automator_factory is not None
            else KaggleAutomator(logger=logger, settings=settings, paths=paths)
        )
        predictions_df = automator.score_delta(
            delta_payload,
            run_date=date_str,
            model_id=settings.hf_model_id,
        )

    merged_df = _merge_predictions_with_clean_delta(
        delta_df,
        predictions_df,
        model_id=settings.hf_model_id,
    )
    valid_df, quarantine_df = validate_silver_scored(merged_df, run_ts=reference_now)

    batch_token = uuid4().hex[:8]
    scored_path: Path | None = None
    if not valid_df.empty:
        scored_path = write_partitioned_parquet(
            valid_df,
            paths.silver_comments_scored,
            date_str,
            filename=f"part_{batch_token}.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_COMMENTS_SCORED_SCHEMA,
        )

    quarantine_path: Path | None = None
    if not quarantine_df.empty:
        quarantine_path = write_partitioned_parquet(
            quarantine_df,
            paths.silver_quarantine,
            date_str,
            filename=f"scored_rejected_{batch_token}.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_QUARANTINE_SCHEMA,
        )

    summary = SilverScoreSummary(
        run_date=date_str,
        delta_candidates=delta_count,
        backend_used=backend,
        valid_scored_rows=len(valid_df),
        quarantined_rows=len(quarantine_df),
        scored_parquet_path=scored_path,
        quarantine_parquet_path=quarantine_path,
    )
    logger.info(
        "Silver score stage complete [%s]: backend=%s, delta=%d, valid=%d, quarantined=%d.",
        summary.run_date,
        summary.backend_used,
        summary.delta_candidates,
        summary.valid_scored_rows,
        summary.quarantined_rows,
    )
    return summary


def run_silver_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    torch_available_fn: Callable[[], bool] = torch_available,
    local_scorer_fn: Callable[..., pd.DataFrame] | None = None,
    automator_factory: Callable[[], Any] | None = None,
) -> SilverSummary:
    """Execute Silver clean followed by Silver incremental sentiment scoring."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")

    clean_summary = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date=date_str,
        now_utc=reference_now,
    )
    score_summary = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date=date_str,
        now_utc=reference_now,
        torch_available_fn=torch_available_fn,
        local_scorer_fn=local_scorer_fn,
        automator_factory=automator_factory,
    )
    return SilverSummary(run_date=date_str, clean=clean_summary, score=score_summary)


def export_colab_delta_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    output_path: Path | None = None,
    run_date: str | None = None,
    now_utc: datetime | None = None,
) -> ColabExportSummary:
    """Clean Bronze comments and export only unscored (comment_id, body_clean) for Colab GPU."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    clean_summary = run_silver_clean_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date=date_str,
        now_utc=reference_now,
    )
    delta_df = _query_unscored_clean_delta(paths)
    target = (
        Path(output_path)
        if output_path is not None
        else (paths.colab_dir / DELTA_INPUT_FILENAME)
    )

    if delta_df.empty:
        target.unlink(missing_ok=True)
        logger.info("No unscored Silver clean comments to export for Colab.")
        return ColabExportSummary(
            run_date=date_str,
            clean=clean_summary,
            delta_rows=0,
            delta_parquet_path=None,
        )

    payload_df = pd.DataFrame(
        {
            "comment_id": delta_df["comment_id"].astype(str),
            "body_clean": delta_df["body_clean"].fillna("").astype(str),
        }
    )
    written_path = atomic_write_parquet(
        payload_df,
        target,
        compression=settings.parquet_compression,
    )
    logger.info(
        "Exported %d unscored delta rows for Colab GPU to %s.",
        len(payload_df),
        written_path,
    )
    return ColabExportSummary(
        run_date=date_str,
        clean=clean_summary,
        delta_rows=len(payload_df),
        delta_parquet_path=written_path,
    )


def import_colab_scored_stage(
    *,
    logger: logging.Logger,
    settings: Settings,
    paths: DataPaths,
    input_path: Path | None = None,
    run_date: str | None = None,
    now_utc: datetime | None = None,
) -> SilverScoreSummary:
    """Import scored_delta.parquet returned from Colab GPU, validate DQ, and write to Silver."""
    reference_now = now_utc or utc_now()
    date_str = run_date or reference_now.strftime("%Y-%m-%d")
    paths.ensure_dirs()

    source = (
        Path(input_path)
        if input_path is not None
        else (paths.colab_dir / SCORED_OUTPUT_FILENAME)
    )
    if not source.exists():
        raise FileNotFoundError(
            f"Colab scored Parquet not found at {source}. "
            f"Run the Colab GPU notebook and place '{SCORED_OUTPUT_FILENAME}' there "
            "(or pass --scored-parquet)."
        )

    predictions_df = read_parquet_file(source)
    if "comment_id" not in predictions_df.columns:
        raise ValueError(
            f"Colab scored Parquet '{source}' is missing required 'comment_id' column."
        )

    delta_df = _query_unscored_clean_delta(paths)
    if delta_df.empty:
        logger.info("No unscored Silver clean comments available; Colab import is a no-op.")
        return SilverScoreSummary(
            run_date=date_str,
            delta_candidates=0,
            backend_used="noop",
            valid_scored_rows=0,
            quarantined_rows=0,
            scored_parquet_path=None,
            quarantine_parquet_path=None,
        )

    pred_ids = set(predictions_df["comment_id"].astype(str))
    matched_delta = delta_df[delta_df["comment_id"].astype(str).isin(pred_ids)].copy()
    if matched_delta.empty:
        logger.info(
            "None of the %d Colab predictions matched unscored Silver rows; import is a no-op.",
            len(predictions_df),
        )
        return SilverScoreSummary(
            run_date=date_str,
            delta_candidates=0,
            backend_used="noop",
            valid_scored_rows=0,
            quarantined_rows=0,
            scored_parquet_path=None,
            quarantine_parquet_path=None,
        )

    merged_df = _merge_predictions_with_clean_delta(
        matched_delta,
        predictions_df,
        model_id=settings.hf_model_id,
    )
    valid_df, quarantine_df = validate_silver_scored(merged_df, run_ts=reference_now)

    batch_token = uuid4().hex[:8]
    scored_path: Path | None = None
    if not valid_df.empty:
        scored_path = write_partitioned_parquet(
            valid_df,
            paths.silver_comments_scored,
            date_str,
            filename=f"part_{batch_token}.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_COMMENTS_SCORED_SCHEMA,
        )

    quarantine_path: Path | None = None
    if not quarantine_df.empty:
        quarantine_path = write_partitioned_parquet(
            quarantine_df,
            paths.silver_quarantine,
            date_str,
            filename=f"scored_rejected_{batch_token}.parquet",
            compression=settings.parquet_compression,
            schema=SILVER_QUARANTINE_SCHEMA,
        )

    summary = SilverScoreSummary(
        run_date=date_str,
        delta_candidates=len(matched_delta),
        backend_used="colab",
        valid_scored_rows=len(valid_df),
        quarantined_rows=len(quarantine_df),
        scored_parquet_path=scored_path,
        quarantine_parquet_path=quarantine_path,
    )
    logger.info(
        "Colab import complete [%s]: matched=%d, valid=%d, quarantined=%d.",
        summary.run_date,
        summary.delta_candidates,
        summary.valid_scored_rows,
        summary.quarantined_rows,
    )
    return summary
