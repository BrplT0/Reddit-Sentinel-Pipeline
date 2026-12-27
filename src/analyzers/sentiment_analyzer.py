from __future__ import annotations

import importlib.util
import inspect
import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from src.core.settings import Settings

_logger = logging.getLogger(__name__)

SCORED_PREDICTION_COLUMNS: list[str] = [
    "comment_id",
    "sentiment_label",
    "sentiment_score",
    "polarity",
    "weighted_sentiment",
    "model_name",
]

_THREE_CLASS_MAP: dict[str, tuple[str, float]] = {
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

_FIVE_CLASS_MAP: dict[str, tuple[str, float]] = {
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

_FIVE_CLASS_HINT_LABELS: frozenset[str] = frozenset(
    {"very negative", "very positive", "label 3", "label 4"}
)

# Worker globals retained for backward compatibility with legacy multiprocessing callers.
model_pipeline_worker: Any = None
model_label_map: dict[int, str] | None = None
current_model_name: str | None = None


def torch_available() -> bool:
    """Return True if both torch and transformers are importable in this runtime."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def _canonical_label_key(raw_label: Any) -> str:
    if raw_label is None:
        return ""
    return re.sub(r"[\s_\-]+", " ", str(raw_label).strip().lower())


def is_five_class_model(model_id_or_name: str, num_labels: int | None = None) -> bool:
    """Determine whether a model produces 5-class polarity outputs."""
    if num_labels is not None:
        return num_labels == 5
    key = (model_id_or_name or "").strip().lower()
    return "tabularisai" in key or key == "distilbert" or "5" in key


def _error_record() -> dict[str, Any]:
    return {
        "sentiment_label": "ERROR",
        "sentiment_score": 0.0,
        "polarity": 0.0,
        "weighted_sentiment": 0.0,
    }


def normalize_sentiment_record(
    raw_label: Any,
    raw_score: Any,
    *,
    five_class: bool = False,
) -> dict[str, Any]:
    """Normalize a single raw classifier prediction into canonical Medallion columns."""
    key = _canonical_label_key(raw_label)
    mapping = _FIVE_CLASS_MAP if five_class else _THREE_CLASS_MAP
    mapped = mapping.get(key)
    if mapped is None:
        return _error_record()

    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return _error_record()

    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        return _error_record()

    bucket, polarity = mapped
    return {
        "sentiment_label": bucket,
        "sentiment_score": score,
        "polarity": polarity,
        "weighted_sentiment": polarity * score,
    }


def normalize_sentiment_outputs(
    raw_outputs: Sequence[Mapping[str, Any]],
    *,
    model_id_or_name: str = "roberta",
    num_labels: int | None = None,
) -> pd.DataFrame:
    """Normalize a sequence of Hugging Face pipeline outputs into a canonical DataFrame."""
    columns = ["sentiment_label", "sentiment_score", "polarity", "weighted_sentiment"]
    if not raw_outputs:
        return pd.DataFrame(columns=columns)

    five_class = is_five_class_model(model_id_or_name, num_labels=num_labels) or any(
        _canonical_label_key(item.get("label")) in _FIVE_CLASS_HINT_LABELS
        for item in raw_outputs
    )

    records = [
        normalize_sentiment_record(
            item.get("label"),
            item.get("score"),
            five_class=five_class,
        )
        for item in raw_outputs
    ]
    return pd.DataFrame(records, columns=columns)


def split_dataframe_chunks(df: pd.DataFrame, num_chunks: int) -> list[pd.DataFrame]:
    """Split a DataFrame into up to num_chunks ordered non-empty slices using iloc."""
    if num_chunks < 1:
        raise ValueError("num_chunks must be >= 1.")
    total = len(df)
    if total == 0:
        return []

    chunk_count = min(num_chunks, total)
    base_size, remainder = divmod(total, chunk_count)
    chunks: list[pd.DataFrame] = []
    start = 0
    for idx in range(chunk_count):
        end = start + base_size + (1 if idx < remainder else 0)
        chunks.append(df.iloc[start:end].copy())
        start = end
    return chunks


def _is_oom_error(exc: Exception) -> bool:
    return exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _clear_cuda_cache_if_available() -> None:
    if importlib.util.find_spec("torch") is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_batched_inference(
    texts: list[str],
    classifier: Any,
    *,
    batch_size: int = 64,
    fallback_batch_size: int = 16,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Run batched sentiment inference with OOM retry and per-batch error isolation."""
    log = logger or _logger
    results: list[dict[str, Any]] = []
    if not texts:
        return results

    effective_batch = max(1, batch_size)
    effective_fallback = max(1, min(fallback_batch_size, effective_batch))

    for start in range(0, len(texts), effective_batch):
        batch = texts[start : start + effective_batch]
        try:
            batch_out = classifier(batch, batch_size=len(batch))
            results.extend(list(batch_out))
        except Exception as exc:
            if _is_oom_error(exc):
                log.warning(
                    "OOM during inference at batch_size=%d; retrying with batch_size=%d.",
                    len(batch),
                    effective_fallback,
                )
                _clear_cuda_cache_if_available()
                for sub_start in range(0, len(batch), effective_fallback):
                    sub_batch = batch[sub_start : sub_start + effective_fallback]
                    try:
                        sub_out = classifier(sub_batch, batch_size=len(sub_batch))
                        results.extend(list(sub_out))
                    except Exception as sub_exc:
                        log.error("Fallback sub-batch inference failed: %s", sub_exc)
                        _clear_cuda_cache_if_available()
                        results.extend({"label": "ERROR", "score": 0.0} for _ in sub_batch)
            else:
                log.error("Batch inference failed: %s", exc)
                results.extend({"label": "ERROR", "score": 0.0} for _ in batch)

    return results


def _build_local_pipeline(
    *,
    model_id: str,
    device_type: str,
    cpu_cores: int,
    logger: logging.Logger,
) -> tuple[Any, int | None]:
    import torch
    from transformers import pipeline

    use_gpu = device_type == "gpu" and torch.cuda.is_available()
    if device_type == "gpu" and not use_gpu:
        logger.warning(
            "device_type='gpu' requested, but CUDA is unavailable; falling back to CPU."
        )

    device_arg = 0 if use_gpu else -1
    extra_kwargs: dict[str, Any] = {}
    if use_gpu:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "CUDA:0"
        sig_params = inspect.signature(pipeline).parameters
        if "dtype" in sig_params:
            extra_kwargs["dtype"] = torch.float16
        else:
            extra_kwargs["torch_dtype"] = torch.float16
        logger.info("Loading model '%s' on GPU:0 (%s, fp16).", model_id, gpu_name)
    else:
        torch.set_num_threads(max(1, cpu_cores))
        logger.info("Loading model '%s' on CPU.", model_id)

    clf = pipeline(
        "sentiment-analysis",
        model=model_id,
        framework="pt",
        truncation=True,
        max_length=512,
        device=device_arg,
        **extra_kwargs,
    )
    config_obj = getattr(getattr(clf, "model", None), "config", None)
    raw_num_labels = getattr(config_obj, "num_labels", None)
    num_labels = int(raw_num_labels) if isinstance(raw_num_labels, int) else None
    return clf, num_labels


def score_comments_local(
    delta_df: pd.DataFrame,
    *,
    settings: Settings,
    logger: logging.Logger,
    device_override: str | None = None,
    classifier: Any | None = None,
    num_labels: int | None = None,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Score delta comments locally using the configured model ID from Settings."""
    if delta_df.empty:
        return pd.DataFrame(columns=SCORED_PREDICTION_COLUMNS)

    text_col = "body_clean" if "body_clean" in delta_df.columns else "body"
    model_id = settings.hf_model_id
    effective_device = (device_override or settings.device_type).strip().lower()

    clf = classifier
    detected_num_labels = num_labels
    if clf is None:
        clf, detected_num_labels = _build_local_pipeline(
            model_id=model_id,
            device_type=effective_device,
            cpu_cores=settings.cpu_cores,
            logger=logger,
        )

    texts = delta_df[text_col].fillna("").astype(str).tolist()
    effective_batch = 128 if effective_device == "gpu" else batch_size
    raw_outputs = run_batched_inference(
        texts,
        clf,
        batch_size=effective_batch,
        fallback_batch_size=16,
        logger=logger,
    )
    normalized = normalize_sentiment_outputs(
        raw_outputs,
        model_id_or_name=model_id,
        num_labels=detected_num_labels,
    )
    normalized.insert(0, "comment_id", delta_df["comment_id"].astype(str).tolist())
    normalized["model_name"] = model_id
    return normalized[SCORED_PREDICTION_COLUMNS]


# ==============================================================================
# Backward-compatible wrappers for legacy main.py until Step 3 replaces it
# ==============================================================================


def load_sentiment_model() -> tuple[Any, dict[int, str], str]:
    settings = Settings.from_ini()
    clf, _ = _build_local_pipeline(
        model_id=settings.hf_model_id,
        device_type=settings.device_type,
        cpu_cores=settings.cpu_cores,
        logger=_logger,
    )
    label_map = getattr(getattr(clf, "model", None), "config", None)
    id2label = dict(getattr(label_map, "id2label", {}) or {})
    return clf, id2label, settings.hf_model_id


def init_worker() -> None:
    global model_pipeline_worker, model_label_map, current_model_name
    _logger.info("Initializing sentiment model for worker process.")
    model_pipeline_worker, model_label_map, current_model_name = load_sentiment_model()


def process_chunk(df_chunk: pd.DataFrame) -> pd.DataFrame:
    global model_pipeline_worker, current_model_name
    if model_pipeline_worker is None:
        init_worker()

    chunk = df_chunk.reset_index(drop=True).copy()
    text_col = "body_clean" if "body_clean" in chunk.columns else "body"
    texts = chunk[text_col].fillna("").astype(str).tolist()
    raw_outputs = run_batched_inference(texts, model_pipeline_worker, logger=_logger)
    normalized = normalize_sentiment_outputs(
        raw_outputs,
        model_id_or_name=str(current_model_name or "roberta"),
    )
    for col in ("sentiment_label", "sentiment_score", "polarity", "weighted_sentiment"):
        chunk[col] = normalized[col]
    return chunk


def analyze_sentiment_batch(text_list: list[str], model: Any) -> list[dict[str, Any]]:
    return run_batched_inference(
        text_list,
        model,
        batch_size=128,
        fallback_batch_size=32,
        logger=_logger,
    )
