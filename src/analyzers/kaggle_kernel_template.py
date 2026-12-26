from __future__ import annotations

DELTA_INPUT_FILENAME = "delta_comments.parquet"
SCORED_OUTPUT_FILENAME = "scored_delta.parquet"

_SCRIPT_TEMPLATE = """from __future__ import annotations

import math
import os
import re
import sys

import pandas as pd
import torch
from transformers import pipeline

MODEL_ID = {model_id!r}
INPUT_FILENAME = {input_filename!r}
OUTPUT_FILENAME = {output_filename!r}
BATCH_SIZE = {batch_size!r}
FALLBACK_BATCH_SIZE = 16

THREE_CLASS_MAP = {{
    "negative": ("NEGATIVE", -1.0),
    "neg": ("NEGATIVE", -1.0),
    "very negative": ("NEGATIVE", -1.0),
    "label 0": ("NEGATIVE", -1.0),
    "1 star": ("NEGATIVE", -1.0),
    "1 stars": ("NEGATIVE", -1.0),
    "neutral": ("NEUTRAL", 0.0),
    "neu": ("NEUTRAL", 0.0),
    "label 1": ("NEUTRAL", 0.0),
    "3 stars": ("NEUTRAL", 0.0),
    "positive": ("POSITIVE", 1.0),
    "pos": ("POSITIVE", 1.0),
    "very positive": ("POSITIVE", 1.0),
    "label 2": ("POSITIVE", 1.0),
    "5 stars": ("POSITIVE", 1.0),
}}

FIVE_CLASS_MAP = {{
    "very negative": ("NEGATIVE", -1.0),
    "label 0": ("NEGATIVE", -1.0),
    "1 star": ("NEGATIVE", -1.0),
    "1 stars": ("NEGATIVE", -1.0),
    "negative": ("NEGATIVE", -0.5),
    "neg": ("NEGATIVE", -0.5),
    "label 1": ("NEGATIVE", -0.5),
    "2 stars": ("NEGATIVE", -0.5),
    "neutral": ("NEUTRAL", 0.0),
    "neu": ("NEUTRAL", 0.0),
    "label 2": ("NEUTRAL", 0.0),
    "3 stars": ("NEUTRAL", 0.0),
    "positive": ("POSITIVE", 0.5),
    "pos": ("POSITIVE", 0.5),
    "label 3": ("POSITIVE", 0.5),
    "4 stars": ("POSITIVE", 0.5),
    "very positive": ("POSITIVE", 1.0),
    "label 4": ("POSITIVE", 1.0),
    "5 stars": ("POSITIVE", 1.0),
}}

FIVE_CLASS_HINTS = {{"very negative", "very positive", "label 3", "label 4"}}


def canonical_key(raw_label: object) -> str:
    if raw_label is None:
        return ""
    return re.sub(r"[\\s_\\-]+", " ", str(raw_label).strip().lower())


def normalize_output(item: dict, *, five_class: bool) -> dict:
    key = canonical_key(item.get("label"))
    mapping = FIVE_CLASS_MAP if five_class else THREE_CLASS_MAP
    mapped = mapping.get(key)
    if mapped is None:
        return {{
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }}
    try:
        score = float(item.get("score"))
    except (TypeError, ValueError):
        return {{
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }}
    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        return {{
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }}
    bucket, polarity = mapped
    return {{
        "sentiment_label": bucket,
        "sentiment_score": score,
        "polarity": polarity,
        "weighted_sentiment": polarity * score,
    }}


def find_input_parquet(filename: str) -> str:
    for root, _, files in os.walk("/kaggle/input"):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"Could not locate {{filename}} under /kaggle/input")


def main() -> int:
    input_path = find_input_parquet(INPUT_FILENAME)
    print(f"Found input parquet: {{input_path}}")
    df = pd.read_parquet(input_path)
    print(f"Loaded {{len(df)}} delta rows.")

    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading {{MODEL_ID}} on device={{device}}")
    classifier = pipeline(
        "sentiment-analysis",
        model=MODEL_ID,
        framework="pt",
        device=device,
        truncation=True,
        max_length=512,
    )
    config_obj = getattr(getattr(classifier, "model", None), "config", None)
    num_labels = getattr(config_obj, "num_labels", None)

    texts = df["body_clean"].fillna("").astype(str).tolist()
    raw_results: list[dict] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        try:
            raw_results.extend(list(classifier(batch, batch_size=len(batch))))
        except Exception as exc:
            if "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError":
                print(f"WARN: CUDA OOM at batch_size={{len(batch)}}, retrying smaller slices.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for sub_start in range(0, len(batch), FALLBACK_BATCH_SIZE):
                    sub_batch = batch[sub_start : sub_start + FALLBACK_BATCH_SIZE]
                    try:
                        raw_results.extend(list(classifier(sub_batch, batch_size=len(sub_batch))))
                    except Exception as sub_exc:
                        print(f"ERROR: sub-batch failed: {{sub_exc}}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raw_results.extend({{"label": "ERROR", "score": 0.0}} for _ in sub_batch)
            else:
                print(f"ERROR: batch failed: {{exc}}")
                raw_results.extend({{"label": "ERROR", "score": 0.0}} for _ in batch)

    five_class = (
        num_labels == 5
        or "tabularisai" in MODEL_ID.lower()
        or "distilbert" in MODEL_ID.lower()
        or any(canonical_key(r.get("label")) in FIVE_CLASS_HINTS for r in raw_results)
    )
    normalized = pd.DataFrame([normalize_output(r, five_class=five_class) for r in raw_results])
    out_df = pd.DataFrame(
        {{
            "comment_id": df["comment_id"].astype(str).tolist(),
            "sentiment_label": normalized["sentiment_label"],
            "sentiment_score": normalized["sentiment_score"],
            "polarity": normalized["polarity"],
            "weighted_sentiment": normalized["weighted_sentiment"],
            "model_name": MODEL_ID,
        }}
    )
    out_df.to_parquet(OUTPUT_FILENAME, index=False, compression="zstd")
    print(f"Wrote {{len(out_df)}} scored rows to {{OUTPUT_FILENAME}}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


def render_kaggle_scoring_script(
    *,
    model_id: str,
    input_filename: str = DELTA_INPUT_FILENAME,
    output_filename: str = SCORED_OUTPUT_FILENAME,
    batch_size: int = 128,
) -> str:
    """Render a self-contained Kaggle GPU scoring script for ZSTD Parquet delta batches."""
    if not model_id.strip():
        raise ValueError("model_id must not be empty.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    return _SCRIPT_TEMPLATE.format(
        model_id=model_id.strip(),
        input_filename=input_filename,
        output_filename=output_filename,
        batch_size=batch_size,
    )
