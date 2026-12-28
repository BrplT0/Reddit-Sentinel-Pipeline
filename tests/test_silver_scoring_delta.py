import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from src.core.paths import DataPaths
from src.core.settings import MODEL_REGISTRY, Settings
from src.pipeline.silver import run_silver_score_stage, run_silver_stage
from src.storage.duckdb_store import query_dataset
from src.storage.parquet_io import write_partitioned_parquet
from src.storage.schemas import BRONZE_COMMENTS_SCHEMA, SILVER_COMMENTS_CLEAN_SCHEMA

FIXED_TS = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


def _write_clean_batch(paths: DataPaths, date_str: str, filename: str, rows: list[dict]):
    df = pd.DataFrame(rows)
    write_partitioned_parquet(
        df,
        paths.silver_comments_clean,
        date_str,
        filename=filename,
        schema=SILVER_COMMENTS_CLEAN_SCHEMA,
    )


def _clean_row(cid: str, body: str = "Merhaba dünya! 😊") -> dict:
    return {
        "comment_id": cid,
        "post_id": "p1",
        "parent_id": "t3_p1",
        "subreddit": "turkey",
        "country": "Turkey",
        "author": "user1",
        "body_raw": body,
        "body_clean": body,
        "comment_score": 5,
        "is_submitter": False,
        "created_utc": FIXED_TS,
        "comment_date": date(2026, 12, 27),
        "cleaned_at_utc": FIXED_TS,
    }


def test_silver_score_incremental_noop_and_cpu_fallback(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings(
        device_type="kaggle_auto",
        model_name="roberta",
        kaggle_min_rows_fallback_cpu=100,
    )
    logger = logging.getLogger("test_silver_score")

    _write_clean_batch(
        paths,
        "2026-12-27",
        "data.parquet",
        [_clean_row("c1"), _clean_row("c2"), _clean_row("c_err")],
    )

    seen_calls: list[list[str]] = []

    def fake_local_scorer(delta_df, *, settings, logger, device_override):
        assert settings.hf_model_id == MODEL_REGISTRY["roberta"]
        assert device_override == "cpu"
        ids = delta_df["comment_id"].tolist()
        seen_calls.append(ids)
        return pd.DataFrame(
            [
                {
                    "comment_id": cid,
                    "sentiment_label": "ERROR" if cid == "c_err" else "POSITIVE",
                    "sentiment_score": 0.0 if cid == "c_err" else 0.88,
                    "polarity": 0.0 if cid == "c_err" else 1.0,
                    "weighted_sentiment": 0.0 if cid == "c_err" else 0.88,
                    "model_name": settings.hf_model_id,
                }
                for cid in ids
            ]
        )

    s1 = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        local_scorer_fn=fake_local_scorer,
    )
    assert s1.backend_used == "cpu_fallback"
    assert s1.delta_candidates == 3
    assert s1.valid_scored_rows == 2
    assert s1.quarantined_rows == 1
    assert seen_calls == [["c1", "c2", "c_err"]]

    # Re-running immediately is a complete noop (c_err is quarantined and not re-scored)
    s2 = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        local_scorer_fn=fake_local_scorer,
    )
    assert s2.backend_used == "noop"
    assert s2.delta_candidates == 0
    assert len(seen_calls) == 1

    # Next-day new clean row triggers scoring ONLY for the new delta id
    _write_clean_batch(paths, "2026-12-28", "data.parquet", [_clean_row("c3")])
    s3 = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-28",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        local_scorer_fn=fake_local_scorer,
    )
    assert s3.delta_candidates == 1
    assert s3.valid_scored_rows == 1
    assert seen_calls == [["c1", "c2", "c_err"], ["c3"]]

    scored_all = query_dataset(paths.silver_comments_scored)
    assert set(scored_all["comment_id"]) == {"c1", "c2", "c3"}


def test_silver_score_routes_to_kaggle_when_torch_missing_or_batch_large(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings(
        device_type="kaggle_auto",
        model_name="distilbert",
        kaggle_min_rows_fallback_cpu=5,
    )
    logger = logging.getLogger("test_silver_kaggle")

    _write_clean_batch(paths, "2026-12-27", "data.parquet", [_clean_row("c1"), _clean_row("c2")])
    kaggle_batches: list[list[str]] = []

    class FakeAutomator:
        def score_delta(self, delta_df, *, run_date, model_id):
            assert model_id == MODEL_REGISTRY["distilbert"]
            ids = delta_df["comment_id"].tolist()
            kaggle_batches.append(ids)
            return pd.DataFrame(
                [
                    {
                        "comment_id": cid,
                        "sentiment_label": "POSITIVE",
                        "sentiment_score": 0.90,
                        "polarity": 0.5,
                        "weighted_sentiment": 0.45,
                        "model_name": model_id,
                    }
                    for cid in ids
                ]
            )

    # Small batch (<5) but torch unavailable -> routes to Kaggle without ImportError
    s_small = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: False,
        automator_factory=FakeAutomator,
    )
    assert s_small.backend_used == "kaggle"
    assert s_small.valid_scored_rows == 2
    assert kaggle_batches == [["c1", "c2"]]

    # Large batch (>=5) even when torch available -> routes to Kaggle
    _write_clean_batch(
        paths,
        "2026-12-28",
        "data.parquet",
        [_clean_row(f"b{i}") for i in range(6)],
    )
    s_large = run_silver_score_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-28",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        automator_factory=FakeAutomator,
    )
    assert s_large.backend_used == "kaggle"
    assert s_large.valid_scored_rows == 6
    assert kaggle_batches == [["c1", "c2"], [f"b{i}" for i in range(6)]]


def test_run_silver_stage_end_to_end_from_bronze(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    settings = Settings(device_type="cpu", model_name="roberta")
    logger = logging.getLogger("test_silver_e2e")

    bronze_df = pd.DataFrame(
        [
            {
                "comment_id": "e1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "germany",
                "country": "Germany",
                "author": "anna",
                "body_raw": "Wunderbares Wetter heute! ☀️",
                "score": 11,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "ingested_at_utc": FIXED_TS,
            }
        ]
    )
    write_partitioned_parquet(
        bronze_df,
        paths.bronze_comments,
        "2026-12-27",
        filename="batch_0001.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )

    def fake_scorer(delta_df, *, settings, logger, device_override):
        return pd.DataFrame(
            {
                "comment_id": delta_df["comment_id"].tolist(),
                "sentiment_label": ["POSITIVE"],
                "sentiment_score": [0.95],
                "polarity": [1.0],
                "weighted_sentiment": [0.95],
                "model_name": [settings.hf_model_id],
            }
        )

    summary = run_silver_stage(
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        local_scorer_fn=fake_scorer,
    )
    assert summary.clean.valid_clean_rows == 1
    assert summary.score.valid_scored_rows == 1
    assert summary.score.backend_used == "cpu"


def test_silver_score_routes_to_modal_and_modal_auto_fallback(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    logger = logging.getLogger("test_silver_modal")

    modal_batches: list[list[str]] = []

    class FakeModalAutomator:
        def score_delta(self, delta_df, *, run_date, model_id):
            assert model_id == MODEL_REGISTRY["roberta"]
            ids = delta_df["comment_id"].tolist()
            modal_batches.append(ids)
            return pd.DataFrame(
                [
                    {
                        "comment_id": cid,
                        "sentiment_label": "POSITIVE",
                        "sentiment_score": 0.92,
                        "polarity": 1.0,
                        "weighted_sentiment": 0.92,
                        "model_name": model_id,
                    }
                    for cid in ids
                ]
            )

    def fake_local_scorer(delta_df, *, settings, logger, device_override):
        assert device_override == "cpu"
        ids = delta_df["comment_id"].tolist()
        return pd.DataFrame(
            [
                {
                    "comment_id": cid,
                    "sentiment_label": "NEUTRAL",
                    "sentiment_score": 0.65,
                    "polarity": 0.0,
                    "weighted_sentiment": 0.0,
                    "model_name": settings.hf_model_id,
                }
                for cid in ids
            ]
        )

    # modal_auto with <5 rows and torch available -> cpu_fallback
    _write_clean_batch(paths, "2026-12-27", "data.parquet", [_clean_row("m1"), _clean_row("m2")])
    s_auto_cpu = run_silver_score_stage(
        logger=logger,
        settings=Settings(device_type="modal_auto", modal_min_rows_fallback_cpu=5),
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        local_scorer_fn=fake_local_scorer,
        modal_automator_factory=FakeModalAutomator,
    )
    assert s_auto_cpu.backend_used == "cpu_fallback"
    assert modal_batches == []

    # explicit modal mode with small batch -> always routes to Modal GPU
    _write_clean_batch(paths, "2026-12-28", "data.parquet", [_clean_row("m3")])
    s_modal = run_silver_score_stage(
        logger=logger,
        settings=Settings(device_type="modal", modal_min_rows_fallback_cpu=100),
        paths=paths,
        run_date="2026-12-28",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: True,
        modal_automator_factory=FakeModalAutomator,
    )
    assert s_modal.backend_used == "modal"
    assert s_modal.valid_scored_rows == 1
    assert modal_batches == [["m3"]]

    # modal_auto when torch is unavailable -> routes to Modal GPU even for small batches
    _write_clean_batch(paths, "2026-12-29", "data.parquet", [_clean_row("m4")])
    s_auto_modal = run_silver_score_stage(
        logger=logger,
        settings=Settings(device_type="modal_auto", modal_min_rows_fallback_cpu=100),
        paths=paths,
        run_date="2026-12-29",
        now_utc=FIXED_TS,
        torch_available_fn=lambda: False,
        modal_automator_factory=FakeModalAutomator,
    )
    assert s_auto_modal.backend_used == "modal"
    assert s_auto_modal.valid_scored_rows == 1
    assert modal_batches == [["m3"], ["m4"]]


def test_modal_max_delta_rows_per_run_caps_balanced_across_countries(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    logger = logging.getLogger("test_modal_cap")

    rows = [_clean_row(f"tr_{i}") for i in range(10)]
    for i in range(2):
        de = _clean_row(f"de_{i}")
        de["country"] = "Germany"
        de["subreddit"] = "germany"
        rows.append(de)

    _write_clean_batch(paths, "2026-12-27", "data.parquet", rows)
    seen_ids: list[str] = []

    class FakeModalAutomator:
        def score_delta(self, delta_df, *, run_date, model_id):
            ids = delta_df["comment_id"].tolist()
            seen_ids.extend(ids)
            return pd.DataFrame(
                [
                    {
                        "comment_id": cid,
                        "sentiment_label": "POSITIVE",
                        "sentiment_score": 0.90,
                        "polarity": 1.0,
                        "weighted_sentiment": 0.90,
                        "model_name": model_id,
                    }
                    for cid in ids
                ]
            )

    summary = run_silver_score_stage(
        logger=logger,
        settings=Settings(device_type="modal", modal_max_delta_rows_per_run=4),
        paths=paths,
        run_date="2026-12-27",
        now_utc=FIXED_TS,
        modal_automator_factory=FakeModalAutomator,
    )
    assert summary.backend_used == "modal"
    assert summary.delta_candidates == 4
    assert summary.valid_scored_rows == 4
    assert len([cid for cid in seen_ids if cid.startswith("de_")]) == 2
    assert len([cid for cid in seen_ids if cid.startswith("tr_")]) == 2

    scored_df = query_dataset(paths.silver_comments_scored)
    assert len(scored_df) == 4
    assert set(scored_df["country"]) == {"Germany", "Turkey"}
