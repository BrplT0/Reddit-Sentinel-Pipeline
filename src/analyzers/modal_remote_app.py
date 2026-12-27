from __future__ import annotations

import inspect
import io
import math
import re
from typing import Any

import modal

HF_CACHE_MOUNT = "/cache/huggingface"
FALLBACK_BATCH_SIZE = 16
_CLASSIFIER_CACHE: dict[str, tuple[Any, int | None]] = {}

THREE_CLASS_MAP: dict[str, tuple[str, float]] = {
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
}

FIVE_CLASS_MAP: dict[str, tuple[str, float]] = {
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
}

FIVE_CLASS_HINTS: frozenset[str] = frozenset(
    {"very negative", "very positive", "label 3", "label 4"}
)


def canonical_modal_key(raw_label: Any) -> str:
    """Normalize a raw model label into a lowercase space-separated key."""
    if raw_label is None:
        return ""
    return re.sub(r"[\s_\-]+", " ", str(raw_label).strip().lower())


def normalize_modal_output(item: dict[str, Any], *, five_class: bool) -> dict[str, Any]:
    """Map a raw Hugging Face output dict into canonical Medallion sentiment fields."""
    key = canonical_modal_key(item.get("label"))
    mapping = FIVE_CLASS_MAP if five_class else THREE_CLASS_MAP
    mapped = mapping.get(key)
    if mapped is None:
        return {
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }
    try:
        score = float(item.get("score"))
    except (TypeError, ValueError):
        return {
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }
    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        return {
            "sentiment_label": "ERROR",
            "sentiment_score": 0.0,
            "polarity": 0.0,
            "weighted_sentiment": 0.0,
        }
    bucket, polarity = mapped
    return {
        "sentiment_label": bucket,
        "sentiment_score": score,
        "polarity": polarity,
        "weighted_sentiment": polarity * score,
    }


app = modal.App("reddit-sentinel-scorer")
hf_cache_volume = modal.Volume.from_name("reddit-sentinel-hf-cache", create_if_missing=True)

scorer_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4,<2.7",
        "transformers>=4.44,<5.0",
        "sentencepiece>=0.2,<0.3",
        "pandas>=2.2,<3.1",
        "pyarrow>=16.0,<20.0",
        "accelerate>=0.33,<2.0",
    )
    .env({"HF_HOME": HF_CACHE_MOUNT, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("src")
)


@app.function(
    image=scorer_image,
    gpu="T4",
    volumes={HF_CACHE_MOUNT: hf_cache_volume},
    timeout=600,
    scaledown_window=2,
)
def score_delta_remote(
    parquet_bytes: bytes,
    model_id: str,
    batch_size: int = 128,
) -> bytes:
    """Run FP16 CUDA sentiment scoring on a ZSTD Parquet byte payload inside Modal GPU."""
    import pandas as pd
    import torch
    from transformers import pipeline

    df = pd.read_parquet(io.BytesIO(parquet_bytes))
    if df.empty:
        empty_out = pd.DataFrame(
            columns=[
                "comment_id",
                "sentiment_label",
                "sentiment_score",
                "polarity",
                "weighted_sentiment",
                "model_name",
            ]
        )
        buf = io.BytesIO()
        empty_out.to_parquet(buf, index=False, compression="zstd")
        return buf.getvalue()

    use_gpu = torch.cuda.is_available()
    device_arg = 0 if use_gpu else -1
    extra_kwargs: dict[str, Any] = {}
    if use_gpu:
        sig_params = inspect.signature(pipeline).parameters
        if "dtype" in sig_params:
            extra_kwargs["dtype"] = torch.float16
        else:
            extra_kwargs["torch_dtype"] = torch.float16
        print(f"Loaded CUDA device: {torch.cuda.get_device_name(0)} (fp16)")
    else:
        print("WARN: CUDA unavailable inside container; running on CPU.")

    cached = _CLASSIFIER_CACHE.get(model_id)
    if cached is not None:
        classifier, num_labels = cached
        print(f"Reusing warm cached model '{model_id}' for {len(df)} delta rows.")
    else:
        print(f"Loading model '{model_id}' for {len(df)} delta rows (batch_size={batch_size}).")
        classifier = pipeline(
            "sentiment-analysis",
            model=model_id,
            framework="pt",
            device=device_arg,
            truncation=True,
            max_length=512,
            **extra_kwargs,
        )
        config_obj = getattr(getattr(classifier, "model", None), "config", None)
        raw_num_labels = getattr(config_obj, "num_labels", None)
        num_labels = int(raw_num_labels) if isinstance(raw_num_labels, int) else None
        _CLASSIFIER_CACHE[model_id] = (classifier, num_labels)

        try:
            hf_cache_volume.commit()
        except Exception:
            pass

    texts = df["body_clean"].fillna("").astype(str).tolist()
    effective_batch = max(1, int(batch_size))
    raw_results: list[dict[str, Any]] = []

    for start in range(0, len(texts), effective_batch):
        batch = texts[start : start + effective_batch]
        try:
            raw_results.extend(list(classifier(batch, batch_size=len(batch))))
        except Exception as exc:
            is_oom = (
                "out of memory" in str(exc).lower()
                or exc.__class__.__name__ == "OutOfMemoryError"
            )
            if is_oom:
                print(f"WARN: CUDA OOM at batch_size={len(batch)}; retrying slices.")
                if use_gpu:
                    torch.cuda.empty_cache()
                for sub_start in range(0, len(batch), FALLBACK_BATCH_SIZE):
                    sub_batch = batch[sub_start : sub_start + FALLBACK_BATCH_SIZE]
                    try:
                        raw_results.extend(list(classifier(sub_batch, batch_size=len(sub_batch))))
                    except Exception as sub_exc:
                        print(f"ERROR: sub-batch failed: {sub_exc}")
                        if use_gpu:
                            torch.cuda.empty_cache()
                        raw_results.extend({"label": "ERROR", "score": 0.0} for _ in sub_batch)
            else:
                print(f"ERROR: batch failed: {exc}")
                raw_results.extend({"label": "ERROR", "score": 0.0} for _ in batch)

    five_class = (
        num_labels == 5
        or "tabularisai" in model_id.lower()
        or "distilbert" in model_id.lower()
        or any(canonical_modal_key(r.get("label")) in FIVE_CLASS_HINTS for r in raw_results)
    )
    normalized = pd.DataFrame(
        [normalize_modal_output(r, five_class=five_class) for r in raw_results]
    )
    out_df = pd.DataFrame(
        {
            "comment_id": df["comment_id"].astype(str).tolist(),
            "sentiment_label": normalized["sentiment_label"],
            "sentiment_score": normalized["sentiment_score"],
            "polarity": normalized["polarity"],
            "weighted_sentiment": normalized["weighted_sentiment"],
            "model_name": model_id,
        }
    )

    out_buf = io.BytesIO()
    out_df.to_parquet(out_buf, index=False, compression="zstd")
    return out_buf.getvalue()
