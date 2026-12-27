"""Manual live end-to-end smoke test for Bronze -> Silver Clean -> Silver Sentiment Scoring.

Run from repository root with Docker:
    # Fast local CPU fallback test (no Kaggle GPU queue):
    docker run --rm --env-file .env reddit-sentinel:pipeline \
        python scripts/smoke_live_silver_kaggle.py --backend cpu

    # Full Kaggle GPU test:
    docker run --rm --env-file .env reddit-sentinel:test \
        python scripts/smoke_live_silver_kaggle.py --backend kaggle

This script never prints secret values, writes all Parquet/checkpoint outputs into a temporary
directory (leaving ./data untouched), scores live comments using the configured multilingual model,
and verifies incremental no-op scoring on a second pass.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import praw  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.core.paths import DataPaths  # noqa: E402
from src.core.settings import (  # noqa: E402
    ConfigurationError,
    KaggleCredentials,
    ModalCredentials,
    RedditCredentials,
    Settings,
)
from src.dashboard.data_loader import query_country_snapshot, query_subreddit_daily  # noqa: E402
from src.pipeline.bronze import run_bronze_stage  # noqa: E402
from src.pipeline.gold import run_gold_stage  # noqa: E402
from src.pipeline.silver import run_silver_clean_stage, run_silver_score_stage  # noqa: E402
from src.storage.duckdb_store import parquet_glob, query_dataset  # noqa: E402
from src.storage.parquet_io import atomic_write_parquet, read_parquet_file  # noqa: E402
from src.storage.schemas import SILVER_COMMENTS_CLEAN_SCHEMA  # noqa: E402
from src.utils.kaggle_automator import KaggleAutomator  # noqa: E402
from src.utils.modal_automator import ModalAutomator  # noqa: E402

_CREDENTIAL_KEYS: tuple[str, ...] = (
    "REDDIT_CLIENT_ID",
    "CLIENT_ID",
    "REDDIT_CLIENT_SECRET",
    "CLIENT_SECRET",
    "REDDIT_USER_AGENT",
    "USER_AGENT",
    "KAGGLE_API_TOKEN",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
)


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("sentinel_silver_smoke")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _sanitize_env() -> None:
    """Normalize BOM, whitespace, line endings, and optional surrounding quotes on env vars."""
    load_dotenv(override=False)

    for raw_key, raw_val in list(os.environ.items()):
        clean_key = raw_key.lstrip("\ufeff").strip()
        if clean_key and clean_key != raw_key and clean_key not in os.environ:
            os.environ[clean_key] = raw_val

    for key in _CREDENTIAL_KEYS:
        if key not in os.environ:
            continue
        val = os.environ[key].strip().strip("\r\n")
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1].strip()
        os.environ[key] = val


def _redact(text: str) -> str:
    redacted = text
    for key in _CREDENTIAL_KEYS:
        secret = os.environ.get(key, "")
        if len(secret) >= 4 and secret in redacted:
            redacted = redacted.replace(secret, "***REDACTED***")
    return redacted


def _mask_handle(handle: str) -> str:
    cleaned = handle.strip()
    if len(cleaned) <= 2:
        return "***"
    return f"{cleaned[:2]}***{cleaned[-1]}"


def _preview(text: object, limit: int = 90) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def _cap_clean_parquet_balanced(parquet_path: Path, max_rows: int) -> tuple[int, int]:
    """Keep a balanced cross-country sample up to max_rows for fast CPU smoke scoring."""
    df = read_parquet_file(parquet_path)
    original_count = len(df)
    if original_count <= max_rows:
        return original_count, original_count

    unique_countries = max(1, int(df["country"].nunique()))
    per_country = max(1, max_rows // unique_countries)

    parts = [
        group.head(per_country)
        for _, group in df.groupby("country", sort=True, group_keys=False)
    ]
    sampled = pd.concat(parts, ignore_index=True)

    if len(sampled) < max_rows:
        picked_ids = set(sampled["comment_id"].astype(str))
        remaining = df[~df["comment_id"].astype(str).isin(picked_ids)]
        needed = max_rows - len(sampled)
        if not remaining.empty and needed > 0:
            sampled = pd.concat([sampled, remaining.head(needed)], ignore_index=True)

    sampled = sampled.head(max_rows).reset_index(drop=True)
    atomic_write_parquet(
        sampled,
        parquet_path,
        compression="zstd",
        schema=SILVER_COMMENTS_CLEAN_SCHEMA,
    )
    return original_count, len(sampled)


def _print_clean_summary(paths: DataPaths) -> None:
    clean_df = query_dataset(paths.silver_comments_clean)
    quarantine_df = query_dataset(paths.silver_quarantine)
    if not quarantine_df.empty and "reason" in quarantine_df.columns:
        counts = quarantine_df["reason"].value_counts().to_dict()
        print(f"quarantine_reasons={counts}")
    if not clean_df.empty:
        print("Sample cleaned comments (max 2):")
        for idx, row in enumerate(clean_df.head(2).itertuples(index=False), start=1):
            print(
                f"  [{idx}] r/{getattr(row, 'subreddit', '')} ({getattr(row, 'country', '')}) "
                f"cid={getattr(row, 'comment_id', '')} "
                f"date={getattr(row, 'comment_date', '')} | "
                f"{_preview(getattr(row, 'body_clean', ''))}"
            )


def _print_scored_summary(paths: DataPaths) -> None:
    scored_glob = parquet_glob(paths.silver_comments_scored)
    if scored_glob is None:
        raise AssertionError("No scored Parquet files written to silver/comments_scored.")

    con = duckdb.connect(":memory:")
    try:
        totals = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT comment_id), "
            "MIN(sentiment_score), MAX(sentiment_score), "
            "MIN(weighted_sentiment), MAX(weighted_sentiment), AVG(weighted_sentiment), "
            "MIN(model_name) "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true)",
            [scored_glob],
        ).fetchone()
        labels = con.execute(
            "SELECT sentiment_label, COUNT(*) "
            "FROM read_parquet(?, hive_partitioning=true, union_by_name=true) "
            "GROUP BY sentiment_label ORDER BY sentiment_label",
            [scored_glob],
        ).fetchall()
    finally:
        con.close()

    total_rows, distinct_ids = int(totals[0]), int(totals[1])
    if total_rows != distinct_ids:
        raise AssertionError(
            f"Duplicate scored comments detected: total={total_rows}, distinct={distinct_ids}"
        )

    label_counts = {str(lbl): int(cnt) for lbl, cnt in labels}
    print(f"total_scored={total_rows} | distinct_scored_ids={distinct_ids}")
    print(f"model_name={totals[7]}")
    print(f"label_counts={label_counts}")
    print(
        f"sentiment_score=[{totals[2]:.4f}, {totals[3]:.4f}] | "
        f"weighted_sentiment=[{totals[4]:.4f}, {totals[5]:.4f}] (avg={totals[6]:.4f})"
    )

    scored_df = query_dataset(paths.silver_comments_scored)
    print("Sample scored comments (max 5):")
    for idx, row in enumerate(scored_df.head(5).itertuples(index=False), start=1):
        print(
            f"  [{idx}] {getattr(row, 'country', '')} r/{getattr(row, 'subreddit', '')} "
            f"{getattr(row, 'sentiment_label', '')} "
            f"conf={float(getattr(row, 'sentiment_score', 0.0)):.3f} "
            f"w={float(getattr(row, 'weighted_sentiment', 0.0)):+.3f} | "
            f"{_preview(getattr(row, 'body_clean', ''))}"
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Bronze -> Silver Clean -> Silver Scoring smoke test."
    )
    parser.add_argument(
        "--backend",
        choices=("modal", "kaggle", "cpu"),
        default="modal",
        help="Scoring backend: 'modal' (serverless T4 GPU), 'kaggle', or 'cpu'.",
    )
    parser.add_argument(
        "--model",
        choices=("roberta", "distilbert"),
        default="roberta",
        help="Configured sentiment model key from MODEL_REGISTRY.",
    )
    parser.add_argument(
        "--max-score-rows",
        type=int,
        default=None,
        help=(
            "Cap cleaned rows sent to scoring "
            "(defaults to 40 for cpu, 50 for modal/kaggle; 0=unlimited)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    start = time.monotonic()
    _configure_stdio()
    _sanitize_env()
    logger = _setup_logger()

    backend_mode: str = args.backend
    model_name: str = args.model
    effective_max_rows = (
        (40 if backend_mode == "cpu" else 50)
        if args.max_score_rows is None
        else max(0, int(args.max_score_rows))
    )

    try:
        reddit_creds = RedditCredentials.from_env()
        kaggle_creds: KaggleCredentials | None = None
        modal_creds: ModalCredentials | None = None
        if backend_mode == "kaggle":
            kaggle_creds = KaggleCredentials.from_env()
            kaggle_creds.validate()
        elif backend_mode == "modal":
            modal_creds = ModalCredentials.from_env()
            modal_creds.validate()
    except ConfigurationError as exc:
        print(f"CONFIG_ERROR: {_redact(str(exc))}")
        return 1

    base_settings = Settings.from_ini()
    if backend_mode == "cpu":
        device_type = "kaggle_auto" if 0 < effective_max_rows < 100 else "cpu"
        fallback_threshold = 100
    elif backend_mode == "modal":
        device_type = "modal"
        fallback_threshold = 0
    else:
        device_type = "kaggle_auto"
        fallback_threshold = 0

    settings = Settings(
        category="europe",
        comment_max_days=7,
        sub_approve_point=1000,
        comment_approve_point=20,
        post_limit=4,
        post_comment_approve_limit=5,
        comment_link_limit=0,
        checkpoint_batch_size=4,
        subreddit_cache_ttl_days=7,
        parquet_compression="zstd",
        min_comment_length=10,
        device_type=device_type,
        model_name=model_name,
        kaggle_dataset_name=base_settings.kaggle_dataset_name,
        kaggle_min_rows_fallback_cpu=fallback_threshold,
        kaggle_poll_interval_seconds=15,
        kaggle_timeout_minutes=20,
        modal_app_name=base_settings.modal_app_name,
        modal_gpu=base_settings.modal_gpu,
        modal_batch_size=base_settings.modal_batch_size,
        modal_min_rows_fallback_cpu=fallback_threshold,
        modal_timeout_seconds=base_settings.modal_timeout_seconds,
    )
    seed_df = pd.DataFrame(
        [
            {"subreddit": "turkey", "country": "Turkey", "category": "europe", "checked": False},
            {
                "subreddit": "unitedkingdom",
                "country": "United Kingdom",
                "category": "europe",
                "checked": False,
            },
        ]
    )

    try:
        reddit = praw.Reddit(
            client_id=reddit_creds.client_id,
            client_secret=reddit_creds.client_secret,
            user_agent=reddit_creds.user_agent,
            ratelimit_seconds=60,
        )
        with tempfile.TemporaryDirectory(prefix="sentinel_silver_smoke_") as tmp_dir:
            paths = DataPaths.from_root(Path(tmp_dir))

            print("=== [1/5] Bronze Live Scrape ===")
            t1 = time.monotonic()
            bronze = run_bronze_stage(
                reddit=reddit,
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
                subreddits_df=seed_df,
            )
            print(
                f"Bronze OK [{time.monotonic() - t1:.1f}s]: "
                f"approved_subs={bronze.approved_subreddits}, posts={bronze.posts_scraped}, "
                f"new_comments={bronze.new_comments}"
            )
            if bronze.new_comments == 0:
                raise AssertionError("Bronze scraped 0 live comments.")

            print("\n=== [2/5] Silver Clean & Data Quality ===")
            t2 = time.monotonic()
            clean = run_silver_clean_stage(
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
            )
            print(
                f"Silver Clean OK [{time.monotonic() - t2:.1f}s]: "
                f"candidates={clean.bronze_candidates}, valid={clean.valid_clean_rows}, "
                f"quarantined={clean.quarantined_rows}"
            )
            _print_clean_summary(paths)
            if clean.valid_clean_rows == 0:
                raise AssertionError("Silver Clean produced 0 valid comments.")

            if effective_max_rows > 0 and clean.clean_parquet_path is not None:
                before_n, after_n = _cap_clean_parquet_balanced(
                    clean.clean_parquet_path,
                    effective_max_rows,
                )
                if after_n < before_n:
                    print(
                        f"Capped clean rows for fast {backend_mode.upper()} smoke scoring: "
                        f"{before_n} -> {after_n}"
                    )

            if backend_mode == "cpu":
                mode_title = "Local CPU"
            elif backend_mode == "modal":
                mode_title = f"Live Modal GPU ({settings.modal_gpu})"
            else:
                mode_title = "Live Kaggle GPU"
            print(f"\n=== [3/5] Silver Score via {mode_title} ===")
            t3 = time.monotonic()

            automator: KaggleAutomator | None = None
            modal_automator: ModalAutomator | None = None
            if backend_mode == "kaggle":
                assert kaggle_creds is not None
                automator = KaggleAutomator(
                    logger=logger,
                    settings=settings,
                    paths=paths,
                    creds=kaggle_creds,
                )
                masked_user = _mask_handle(automator.username)
                print(
                    f"Kaggle target initialized: username_masked={masked_user}, "
                    f"model={settings.hf_model_id}"
                )
                score = run_silver_score_stage(
                    logger=logger,
                    settings=settings,
                    paths=paths,
                    run_date="2026-12-27",
                    automator_factory=lambda: automator,
                )
                expected_backends = ("kaggle",)
            elif backend_mode == "modal":
                assert modal_creds is not None
                modal_automator = ModalAutomator(
                    logger=logger,
                    settings=settings,
                    creds=modal_creds,
                )
                print(
                    f"Modal target initialized: gpu={settings.modal_gpu}, "
                    f"batch_size={settings.modal_batch_size}, "
                    f"model={settings.hf_model_id}"
                )
                score = run_silver_score_stage(
                    logger=logger,
                    settings=settings,
                    paths=paths,
                    run_date="2026-12-27",
                    modal_automator_factory=lambda: modal_automator,
                )
                expected_backends = ("modal",)
            else:
                print(
                    f"Local CPU scoring target: model={settings.hf_model_id}, "
                    f"device_type={settings.device_type}"
                )
                score = run_silver_score_stage(
                    logger=logger,
                    settings=settings,
                    paths=paths,
                    run_date="2026-12-27",
                )
                expected_backends = ("cpu", "cpu_fallback")

            print(
                f"Silver Score OK [{time.monotonic() - t3:.1f}s]: "
                f"backend={score.backend_used}, delta={score.delta_candidates}, "
                f"valid={score.valid_scored_rows}, quarantined={score.quarantined_rows}"
            )
            if score.backend_used not in expected_backends or score.valid_scored_rows == 0:
                raise AssertionError(
                    f"Unexpected score result: backend={score.backend_used}, "
                    f"valid={score.valid_scored_rows}"
                )
            _print_scored_summary(paths)

            print("\n=== [4/5] Incremental Delta No-Op Check ===")
            noop = run_silver_score_stage(
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
                automator_factory=(lambda: automator) if automator is not None else None,
                modal_automator_factory=(
                    (lambda: modal_automator) if modal_automator is not None else None
                ),
            )
            print(f"No-op check: backend={noop.backend_used}, delta={noop.delta_candidates}")
            if noop.backend_used != "noop" or noop.delta_candidates != 0:
                raise AssertionError(
                    f"Expected noop on second run, got backend={noop.backend_used}, "
                    f"delta={noop.delta_candidates}"
                )

            print("\n=== [5/5] Gold DuckDB Aggregation & Dashboard Loader ===")
            t5 = time.monotonic()
            gold = run_gold_stage(
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
            )
            print(
                f"Gold OK [{time.monotonic() - t5:.1f}s]: "
                f"scored_input={gold.scored_comments_input}, "
                f"country_daily={gold.country_daily_rows}, "
                f"country_snapshot={gold.country_snapshot_rows}, "
                f"subreddit_daily={gold.subreddit_daily_rows}"
            )
            if gold.country_daily_rows == 0 or gold.country_snapshot_rows == 0:
                raise AssertionError("Gold stage produced empty daily or snapshot tables.")

            snap_df = query_country_snapshot(paths.gold_dir, min_comments=1)
            sub_df = query_subreddit_daily(paths.gold_dir, min_comments=1)
            print(
                f"Dashboard Loader OK: snapshot_rows={len(snap_df)}, "
                f"subreddit_rows={len(sub_df)}"
            )
            for row in snap_df.itertuples(index=False):
                print(
                    f"  {row.country} ({row.comment_date}): "
                    f"happiness={float(row.happiness_value):+.3f}, "
                    f"comments={int(row.comment_count)}, "
                    f"pos/neu/neg={float(row.positive_ratio):.1%}/"
                    f"{float(row.neutral_ratio):.1%}/{float(row.negative_ratio):.1%}"
                )

    except Exception as exc:
        elapsed = time.monotonic() - start
        print(f"\nSMOKE_ERROR: {_redact(f'{type(exc).__name__}: {exc}')}")
        print("\n[SILVER SMOKE RESULT]")
        print(f"BACKEND={backend_mode}")
        print("SILVER_SMOKE_OK=False")
        print(f"ELAPSED_SECONDS={elapsed:.1f}")
        return 1

    elapsed = time.monotonic() - start
    print("\n[SILVER SMOKE RESULT]")
    print(f"BACKEND={backend_mode}")
    print("SILVER_SMOKE_OK=True")
    print(f"ELAPSED_SECONDS={elapsed:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
