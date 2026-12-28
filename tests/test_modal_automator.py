from __future__ import annotations

import io
import logging

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.analyzers.modal_remote_app import app, normalize_modal_output, score_delta_remote
from src.core.settings import ModalCredentials, Settings
from src.utils.modal_automator import (
    ModalAuthError,
    ModalAutomator,
    ModalExecutionError,
    ModalTimeoutError,
)


def _to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf, compression="zstd")
    return buf.getvalue()


def test_modal_automator_sends_only_delta_columns_and_chunks():
    seen_chunks: list[tuple[list[str], int, str, int]] = []

    def fake_runner(
        parquet_bytes: bytes,
        *,
        model_id: str,
        batch_size: int,
        gpu: str,
        timeout_seconds: int,
    ):
        chunk_df = pq.read_table(io.BytesIO(parquet_bytes)).to_pandas()
        assert list(chunk_df.columns) == ["comment_id", "body_clean"]
        seen_chunks.append((chunk_df["comment_id"].tolist(), batch_size, gpu, timeout_seconds))
        scored = pd.DataFrame(
            {
                "comment_id": chunk_df["comment_id"].tolist(),
                "sentiment_label": ["POSITIVE"] * len(chunk_df),
                "sentiment_score": [0.91] * len(chunk_df),
                "polarity": [1.0] * len(chunk_df),
                "weighted_sentiment": [0.91] * len(chunk_df),
                "model_name": [model_id] * len(chunk_df),
            }
        )
        return _to_parquet_bytes(scored)

    settings = Settings(
        device_type="modal",
        modal_gpu="T4",
        modal_batch_size=64,
        modal_timeout_seconds=300,
    )
    automator = ModalAutomator(
        logger=logging.getLogger("test_modal"),
        settings=settings,
        creds=ModalCredentials(token_id="ak-test", token_secret="as-test"),
        remote_runner=fake_runner,
        chunk_size=2,
        show_modal_logs=False,
    )

    df = pd.DataFrame(
        {
            "comment_id": ["c1", "c2", "c3"],
            "body_clean": ["Great!", "Harika!", "Awesome!"],
            "author": ["secret_a", "secret_b", "secret_c"],
            "subreddit": ["turkey", "germany", "france"],
        }
    )
    result = automator.score_delta(df, run_date="2026-12-27", model_id=settings.hf_model_id)
    assert result["comment_id"].tolist() == ["c1", "c2", "c3"]
    assert seen_chunks == [
        (["c1", "c2"], 64, "T4", 300),
        (["c3"], 64, "T4", 300),
    ]


def test_modal_automator_classifies_auth_timeout_and_bad_payload():
    settings = Settings(device_type="modal")
    creds = ModalCredentials(token_id="ak-test", token_secret="as-test")
    df = pd.DataFrame({"comment_id": ["c1"], "body_clean": ["Hello"]})

    def auth_fail(*args, **kwargs):
        raise RuntimeError("401 Unauthenticated: invalid token")

    with pytest.raises(ModalAuthError):
        ModalAutomator(
            logger=logging.getLogger("test_modal"),
            settings=settings,
            creds=creds,
            remote_runner=auth_fail,
        ).score_delta(df, run_date="2026-12-27", model_id=settings.hf_model_id)

    def timeout_fail(*args, **kwargs):
        raise RuntimeError("FunctionTimeoutError: execution timed out")

    with pytest.raises(ModalTimeoutError):
        ModalAutomator(
            logger=logging.getLogger("test_modal"),
            settings=settings,
            creds=creds,
            remote_runner=timeout_fail,
        ).score_delta(df, run_date="2026-12-27", model_id=settings.hf_model_id)

    def missing_col(*args, **kwargs):
        return _to_parquet_bytes(pd.DataFrame({"wrong": [1]}))

    with pytest.raises(ModalExecutionError, match="missing 'comment_id'"):
        ModalAutomator(
            logger=logging.getLogger("test_modal"),
            settings=settings,
            creds=creds,
            remote_runner=missing_col,
        ).score_delta(df, run_date="2026-12-27", model_id=settings.hf_model_id)


def test_modal_remote_app_imports_and_normalizes_outputs():
    assert app.name == "reddit-sentinel-scorer"
    assert score_delta_remote is not None

    pos_3 = normalize_modal_output({"label": "positive", "score": 0.85}, five_class=False)
    assert pos_3 == {
        "sentiment_label": "POSITIVE",
        "sentiment_score": 0.85,
        "polarity": 1.0,
        "weighted_sentiment": 0.85,
    }

    neg_5 = normalize_modal_output({"label": "Negative", "score": 0.80}, five_class=True)
    assert neg_5 == {
        "sentiment_label": "NEGATIVE",
        "sentiment_score": 0.80,
        "polarity": -0.5,
        "weighted_sentiment": -0.40,
    }

    err = normalize_modal_output({"label": "UNKNOWN", "score": 0.50}, five_class=False)
    assert err["sentiment_label"] == "ERROR"
