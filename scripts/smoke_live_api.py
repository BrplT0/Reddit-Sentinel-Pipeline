"""Manual live API smoke test for Reddit Bronze ingestion and Kaggle authentication.

Run from repository root with Docker:
    docker run --rm --env-file .env reddit-sentinel:test python scripts/smoke_live_api.py

This script never prints secret values, never uploads data or starts GPU kernels, and writes
all Parquet/checkpoint outputs into a temporary directory so ./data remains untouched.
"""

from __future__ import annotations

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
    RedditCredentials,
    Settings,
)
from src.pipeline.bronze import run_bronze_stage  # noqa: E402
from src.storage.duckdb_store import parquet_glob, query_dataset  # noqa: E402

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
    logger = logging.getLogger("sentinel_smoke")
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
    """Replace any loaded credential value (length >= 4) with a redaction marker."""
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


def _verify_bronze_outputs(paths: DataPaths) -> None:
    subs_df = query_dataset(paths.bronze_subreddits)
    posts_df = query_dataset(paths.bronze_posts)
    comments_df = query_dataset(paths.bronze_comments)

    comments_glob = parquet_glob(paths.bronze_comments)
    total_comments = 0
    distinct_comment_ids = 0
    partition_count = 0
    if comments_glob is not None:
        con = duckdb.connect(":memory:")
        try:
            row = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT comment_id), COUNT(DISTINCT date) "
                "FROM read_parquet(?, hive_partitioning=true, union_by_name=true)",
                [comments_glob],
            ).fetchone()
            if row is not None:
                total_comments, distinct_comment_ids, partition_count = (
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                )
        finally:
            con.close()

    print("\n--- DuckDB & Parquet Verification ---")
    print(f"subreddits_rows={len(subs_df)} | posts_rows={len(posts_df)}")
    print(
        f"total_comments={total_comments} | distinct_comment_ids={distinct_comment_ids} "
        f"| comment_partitions={partition_count}"
    )
    if total_comments != distinct_comment_ids:
        raise AssertionError(
            f"Duplicate comments detected: total={total_comments}, distinct={distinct_comment_ids}"
        )

    if not comments_df.empty:
        print("\nSample live comments (max 3):")
        sample = comments_df.head(3)
        for idx, row in enumerate(sample.itertuples(index=False), start=1):
            raw_body = str(getattr(row, "body_raw", "") or "")
            preview = re.sub(r"\s+", " ", raw_body).strip()[:90]
            print(
                f"  [{idx}] r/{getattr(row, 'subreddit', '')} "
                f"({getattr(row, 'country', '')}) "
                f"post={getattr(row, 'post_id', '')} "
                f"cid={getattr(row, 'comment_id', '')} "
                f"score={getattr(row, 'score', 0)} "
                f"created={getattr(row, 'created_utc', '')} | {preview}"
            )


def _run_reddit_smoke(logger: logging.Logger) -> tuple[bool, str]:
    print("=== [1/2] Reddit Live Bronze Smoke Test ===")
    try:
        creds = RedditCredentials.from_env()
    except ConfigurationError as exc:
        msg = _redact(f"{type(exc).__name__}: {exc}")
        print(f"REDDIT_ERROR: {msg}")
        return False, msg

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
    settings = Settings(
        category="europe",
        comment_max_days=7,
        sub_approve_point=1000,
        comment_approve_point=20,
        post_limit=8,
        post_comment_approve_limit=1,
        comment_link_limit=0,
        checkpoint_batch_size=3,
        subreddit_cache_ttl_days=7,
        parquet_compression="zstd",
    )

    try:
        reddit = praw.Reddit(
            client_id=creds.client_id,
            client_secret=creds.client_secret,
            user_agent=creds.user_agent,
            ratelimit_seconds=60,
        )
        with tempfile.TemporaryDirectory(prefix="sentinel_smoke_") as tmp_dir:
            paths = DataPaths.from_root(Path(tmp_dir))

            t1 = time.monotonic()
            s1 = run_bronze_stage(
                reddit=reddit,
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
                subreddits_df=seed_df,
            )
            print(
                f"Pass 1 (cold) [{time.monotonic() - t1:.1f}s]: "
                f"approved_subs={s1.approved_subreddits}, cached={s1.cached_subreddits}, "
                f"posts={s1.posts_scraped}, approved_posts={s1.approved_posts}, "
                f"new_comments={s1.new_comments}, skipped_posts={s1.skipped_posts}"
            )

            t2 = time.monotonic()
            s2 = run_bronze_stage(
                reddit=reddit,
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-27",
                subreddits_df=seed_df,
            )
            print(
                f"Pass 2 (same-day idempotent) [{time.monotonic() - t2:.1f}s]: "
                f"cached={s2.cached_subreddits}, new_comments={s2.new_comments}, "
                f"skipped_posts={s2.skipped_posts}"
            )
            if s2.cached_subreddits != 2 or s2.new_comments != 0:
                raise AssertionError(
                    f"Pass 2 failed expectations: cached={s2.cached_subreddits}, "
                    f"new_comments={s2.new_comments}"
                )

            t3 = time.monotonic()
            s3 = run_bronze_stage(
                reddit=reddit,
                logger=logger,
                settings=settings,
                paths=paths,
                run_date="2026-12-28",
                subreddits_df=seed_df,
            )
            print(
                f"Pass 3 (next-day incremental) [{time.monotonic() - t3:.1f}s]: "
                f"cached={s3.cached_subreddits}, new_comments={s3.new_comments}, "
                f"skipped_posts={s3.skipped_posts}"
            )
            if s3.cached_subreddits != 2:
                raise AssertionError(
                    f"Pass 3 failed cache expectation: cached={s3.cached_subreddits}"
                )

            _verify_bronze_outputs(paths)
            return True, "OK"
    except Exception as exc:
        msg = _redact(f"{type(exc).__name__}: {exc}")
        print(f"REDDIT_ERROR: {msg}")
        return False, msg


def _run_kaggle_smoke() -> tuple[bool | None, str]:
    print("\n=== [2/2] Kaggle Auth & Token Introspection Ping ===")
    creds = KaggleCredentials.from_env()
    try:
        creds.validate()
    except ConfigurationError as exc:
        msg = _redact(f"{type(exc).__name__}: {exc}")
        print(f"KAGGLE_SKIPPED: {msg}")
        return None, "SKIPPED (credentials not set)"

    try:
        import kaggle

        api = kaggle.api
        auth_method = str(api.config_values.get("auth_method", "unknown"))
        resolved_user = str(api.config_values.get("username", "") or "")
        datasets = api.dataset_list(mine=True)
        print(
            f"auth_ok=True | auth_method={auth_method} | "
            f"username_masked={_mask_handle(resolved_user)} | "
            f"owned_datasets_count={len(datasets)}"
        )
        return True, "OK"
    except SystemExit as exc:
        msg = _redact(f"Kaggle SDK rejected credentials (exit code {exc.code}).")
        print(f"KAGGLE_ERROR: {msg}")
        return False, msg
    except Exception as exc:
        msg = _redact(f"{type(exc).__name__}: {exc}")
        print(f"KAGGLE_ERROR: {msg}")
        return False, msg


def main() -> int:
    start = time.monotonic()
    _configure_stdio()
    _sanitize_env()
    logger = _setup_logger()

    reddit_ok, reddit_detail = _run_reddit_smoke(logger)
    kaggle_ok, kaggle_detail = _run_kaggle_smoke()
    elapsed = time.monotonic() - start

    print("\n[SMOKE TEST RESULT]")
    print(f"REDDIT_BRONZE_OK={reddit_ok} ({reddit_detail})")
    print(f"KAGGLE_AUTH_OK={kaggle_ok} ({kaggle_detail})")
    print(f"ELAPSED_SECONDS={elapsed:.1f}")

    if not reddit_ok:
        return 1
    if kaggle_ok is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
