import ast
import logging

import pandas as pd
import pytest

from src.analyzers.kaggle_kernel_template import render_kaggle_scoring_script
from src.analyzers.sentiment_analyzer import (
    normalize_sentiment_outputs,
    normalize_sentiment_record,
    score_comments_local,
    split_dataframe_chunks,
)
from src.core.settings import MODEL_REGISTRY, Settings


def test_normalize_three_class_cardiffnlp_outputs():
    raw = [
        {"label": "negative", "score": 0.90},
        {"label": "neutral", "score": 0.70},
        {"label": "positive", "score": 0.80},
        {"label": "LABEL_0", "score": 0.50},
        {"label": "LABEL_1", "score": 0.60},
        {"label": "LABEL_2", "score": 0.95},
    ]
    df = normalize_sentiment_outputs(raw, model_id_or_name=MODEL_REGISTRY["roberta"])

    assert df["sentiment_label"].tolist() == [
        "NEGATIVE",
        "NEUTRAL",
        "POSITIVE",
        "NEGATIVE",
        "NEUTRAL",
        "POSITIVE",
    ]
    assert df["polarity"].tolist() == [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]
    assert df["weighted_sentiment"].tolist() == pytest.approx([-0.9, 0.0, 0.8, -0.5, 0.0, 0.95])


def test_normalize_five_class_tabularisai_outputs():
    raw = [
        {"label": "Very Negative", "score": 0.80},
        {"label": "Negative", "score": 0.60},
        {"label": "Neutral", "score": 0.50},
        {"label": "Positive", "score": 0.70},
        {"label": "Very Positive", "score": 0.90},
        {"label": "LABEL_1", "score": 0.40},
        {"label": "LABEL_3", "score": 0.50},
    ]
    df = normalize_sentiment_outputs(raw, model_id_or_name=MODEL_REGISTRY["distilbert"])

    assert df["sentiment_label"].tolist() == [
        "NEGATIVE",
        "NEGATIVE",
        "NEUTRAL",
        "POSITIVE",
        "POSITIVE",
        "NEGATIVE",
        "POSITIVE",
    ]
    assert df["polarity"].tolist() == [-1.0, -0.5, 0.0, 0.5, 1.0, -0.5, 0.5]
    assert df["weighted_sentiment"].tolist() == pytest.approx(
        [-0.8, -0.3, 0.0, 0.35, 0.9, -0.2, 0.25]
    )


@pytest.mark.parametrize(
    ("label", "score"),
    [
        ("UNKNOWN", 0.5),
        ("ERROR", 0.0),
        (None, 0.8),
        ("positive", 1.5),
        ("negative", -0.2),
        ("neutral", float("nan")),
    ],
)
def test_normalize_invalid_record_returns_error_marker(label, score):
    rec = normalize_sentiment_record(label, score, five_class=False)
    assert rec["sentiment_label"] == "ERROR"
    assert rec["sentiment_score"] == 0.0
    assert rec["polarity"] == 0.0
    assert rec["weighted_sentiment"] == 0.0


def test_split_dataframe_chunks_pandas3_safe():
    empty = pd.DataFrame({"comment_id": []})
    assert split_dataframe_chunks(empty, 4) == []

    df = pd.DataFrame({"comment_id": [f"c{i}" for i in range(5)]})
    chunks = split_dataframe_chunks(df, 3)
    assert [len(c) for c in chunks] == [2, 2, 1]
    assert pd.concat(chunks)["comment_id"].tolist() == df["comment_id"].tolist()

    more_chunks = split_dataframe_chunks(df.iloc[:2], 5)
    assert len(more_chunks) == 2

    with pytest.raises(ValueError):
        split_dataframe_chunks(df, 0)


def test_score_comments_local_handles_oom_retry_and_partial_failure():
    class FakeOOMError(RuntimeError):
        pass

    calls: list[int] = []

    def fake_classifier(batch: list[str], batch_size: int):
        calls.append(len(batch))
        if len(batch) > 16:
            raise FakeOOMError("CUDA out of memory.")
        if any("FAIL_SUB" in txt for txt in batch):
            raise RuntimeError("corrupt token sequence")
        return [{"label": "positive", "score": 0.85} for _ in batch]

    texts = [f"normal comment {i}" for i in range(18)]
    texts[0] = "FAIL_SUB trigger comment"
    delta_df = pd.DataFrame({"comment_id": [f"c{i}" for i in range(18)], "body_clean": texts})

    settings = Settings(model_name="roberta", device_type="cpu")
    logger = logging.getLogger("test_local_scorer")
    scored = score_comments_local(
        delta_df,
        settings=settings,
        logger=logger,
        classifier=fake_classifier,
        batch_size=18,
    )

    assert calls == [18, 16, 2]
    assert len(scored) == 18
    assert scored["model_name"].eq(MODEL_REGISTRY["roberta"]).all()
    assert (scored.iloc[:16]["sentiment_label"] == "ERROR").all()
    assert (scored.iloc[16:]["sentiment_label"] == "POSITIVE").all()


@pytest.mark.parametrize("model_key", ["roberta", "distilbert"])
def test_render_kaggle_scoring_script_is_valid_python_parquet(model_key):
    model_id = MODEL_REGISTRY[model_key]
    script = render_kaggle_scoring_script(model_id=model_id)
    ast.parse(script)
    assert model_id in script
    assert "delta_comments.parquet" in script
    assert "scored_delta.parquet" in script
    assert "compression=\"zstd\"" in script
    assert "protobuf==3.20.3" not in script
