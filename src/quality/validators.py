from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

import pandas as pd
import pyarrow as pa

from src.core.timeutils import utc_now
from src.storage.schemas import (
    SILVER_COMMENTS_CLEAN_SCHEMA,
    SILVER_COMMENTS_SCORED_SCHEMA,
    SILVER_QUARANTINE_SCHEMA,
    empty_dataframe,
)
from src.utils.cleaners import clean_comment_body, is_bot_or_deleted

VALID_SENTIMENT_LABELS: frozenset[str] = frozenset({"POSITIVE", "NEUTRAL", "NEGATIVE"})
_REQUIRED_GOLD_DAILY_COLS: frozenset[str] = frozenset(
    {
        "country",
        "comment_date",
        "comment_count",
        "happiness_value",
        "positive_ratio",
        "neutral_ratio",
        "negative_ratio",
    }
)


class DataQualityError(ValueError):
    """Raised when post-filter or analytical Data Quality assertions fail."""


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_required_str(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text if text else None


def _parse_utc_timestamp(value: Any) -> pd.Timestamp | None:
    if _is_missing(value):
        return None
    try:
        ts = pd.to_datetime(value, utc=True, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts


def _parse_finite_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_int(value: Any, default: int = 0) -> int:
    if _is_missing(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_bool(value: Any, default: bool = False) -> bool:
    if _is_missing(value):
        return default
    return bool(value)


def _serialize_payload(record: dict[str, Any]) -> str:
    payload: dict[str, Any] = {}
    for key, val in record.items():
        if key in {"body_raw", "body_clean", "body"} and isinstance(val, str) and len(val) > 500:
            payload[key] = val[:500]
        elif _is_missing(val):
            payload[key] = None
        else:
            payload[key] = val
    return json.dumps(payload, ensure_ascii=False, default=str)


def _make_quarantine_row(
    record: dict[str, Any],
    *,
    stage: str,
    reason: str,
    quarantined_at_utc: datetime,
) -> dict[str, Any]:
    return {
        "comment_id": _clean_required_str(record.get("comment_id")),
        "post_id": _clean_required_str(record.get("post_id")),
        "subreddit": _clean_required_str(record.get("subreddit")),
        "country": _clean_required_str(record.get("country")),
        "stage": stage,
        "reason": reason,
        "raw_payload": _serialize_payload(record),
        "quarantined_at_utc": quarantined_at_utc,
    }


def _to_schema_df(rows: list[dict[str, Any]], schema: pa.Schema) -> pd.DataFrame:
    if not rows:
        return empty_dataframe(schema)
    table = pa.Table.from_pandas(pd.DataFrame(rows), schema=schema, preserve_index=False)
    return table.to_pandas()


def validate_silver_clean(
    df: pd.DataFrame,
    *,
    min_comment_length: int = 10,
    run_ts: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and clean raw comment rows, splitting into (valid_df, quarantine_df)."""
    reference_ts = run_ts or utc_now()
    if df.empty:
        return (
            empty_dataframe(SILVER_COMMENTS_CLEAN_SCHEMA),
            empty_dataframe(SILVER_QUARANTINE_SCHEMA),
        )

    valid_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for record in df.to_dict(orient="records"):
        comment_id = _clean_required_str(record.get("comment_id"))
        post_id = _clean_required_str(record.get("post_id"))
        subreddit = _clean_required_str(record.get("subreddit"))
        country = _clean_required_str(record.get("country"))
        created_ts = _parse_utc_timestamp(record.get("created_utc"))

        if not all((comment_id, post_id, subreddit, country)) or created_ts is None:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_clean",
                    reason="missing_required_field",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        assert comment_id is not None and post_id is not None
        assert subreddit is not None and country is not None

        if comment_id in seen_ids:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_clean",
                    reason="duplicate_comment_id",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        author_val = record.get("author")
        body_raw_val = record.get("body_raw") if "body_raw" in record else record.get("body")
        rejected, reason = is_bot_or_deleted(author_val, body_raw_val)
        if rejected:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_clean",
                    reason=reason,
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        existing_clean = record.get("body_clean")
        if "body_clean" in record and not _is_missing(existing_clean):
            body_clean = str(existing_clean).strip()
        else:
            body_clean = clean_comment_body(body_raw_val)

        if len(body_clean) < min_comment_length:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_clean",
                    reason="too_short",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        score_raw = (
            record.get("comment_score")
            if "comment_score" in record and not _is_missing(record.get("comment_score"))
            else record.get("score")
        )
        parent_raw = record.get("parent_id")
        parent_id = "" if _is_missing(parent_raw) else str(parent_raw).strip()

        seen_ids.add(comment_id)
        valid_rows.append(
            {
                "comment_id": comment_id,
                "post_id": post_id,
                "parent_id": parent_id,
                "subreddit": subreddit,
                "country": country,
                "author": str(author_val).strip(),
                "body_raw": "" if _is_missing(body_raw_val) else str(body_raw_val),
                "body_clean": body_clean,
                "comment_score": _parse_int(score_raw, default=0),
                "is_submitter": _parse_bool(record.get("is_submitter"), default=False),
                "created_utc": created_ts,
                "comment_date": created_ts.date(),
                "cleaned_at_utc": reference_ts,
            }
        )

    valid_df = _to_schema_df(valid_rows, SILVER_COMMENTS_CLEAN_SCHEMA)
    quarantine_df = _to_schema_df(quarantine_rows, SILVER_QUARANTINE_SCHEMA)

    if not valid_df.empty:
        if valid_df["comment_id"].duplicated().any():
            raise DataQualityError("Duplicate comment_id found in validated silver_clean output.")
        required_cols = [
            "comment_id",
            "post_id",
            "subreddit",
            "country",
            "body_clean",
            "created_utc",
            "comment_date",
        ]
        if valid_df[required_cols].isna().any().any():
            raise DataQualityError("Null required field found in validated silver_clean output.")
        if (valid_df["body_clean"].str.len() < min_comment_length).any():
            raise DataQualityError(
                f"body_clean shorter than min_comment_length={min_comment_length} in output."
            )

    return valid_df, quarantine_df


def validate_silver_scored(
    df: pd.DataFrame,
    *,
    run_ts: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate scored comment rows, quarantining invalid labels, scores, or duplicates."""
    reference_ts = run_ts or utc_now()
    if df.empty:
        return (
            empty_dataframe(SILVER_COMMENTS_SCORED_SCHEMA),
            empty_dataframe(SILVER_QUARANTINE_SCHEMA),
        )

    valid_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for record in df.to_dict(orient="records"):
        comment_id = _clean_required_str(record.get("comment_id"))
        post_id = _clean_required_str(record.get("post_id"))
        subreddit = _clean_required_str(record.get("subreddit"))
        country = _clean_required_str(record.get("country"))
        body_clean = _clean_required_str(record.get("body_clean"))
        created_ts = _parse_utc_timestamp(record.get("created_utc"))

        if not all((comment_id, post_id, subreddit, country, body_clean)) or created_ts is None:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="missing_required_field",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        assert comment_id is not None and post_id is not None
        assert subreddit is not None and country is not None and body_clean is not None

        if comment_id in seen_ids:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="duplicate_comment_id",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        raw_label = _clean_required_str(record.get("sentiment_label"))
        sentiment_label = raw_label.upper() if raw_label is not None else ""
        if sentiment_label not in VALID_SENTIMENT_LABELS:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="invalid_sentiment_label",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        sentiment_score = _parse_finite_float(record.get("sentiment_score"))
        if sentiment_score is None or not (0.0 <= sentiment_score <= 1.0):
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="invalid_sentiment_score",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        polarity = _parse_finite_float(record.get("polarity"))
        weighted_sentiment = _parse_finite_float(record.get("weighted_sentiment"))
        if (
            polarity is None
            or weighted_sentiment is None
            or not (-1.0 <= polarity <= 1.0)
            or not (-1.0 <= weighted_sentiment <= 1.0)
        ):
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="invalid_polarity_or_weight",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        model_name = _clean_required_str(record.get("model_name"))
        if model_name is None:
            quarantine_rows.append(
                _make_quarantine_row(
                    record,
                    stage="silver_scored",
                    reason="missing_model_name",
                    quarantined_at_utc=reference_ts,
                )
            )
            continue

        cleaned_ts = _parse_utc_timestamp(record.get("cleaned_at_utc")) or reference_ts
        scored_ts = _parse_utc_timestamp(record.get("scored_at_utc")) or reference_ts
        parent_raw = record.get("parent_id")
        body_raw_val = record.get("body_raw")
        author_val = record.get("author")

        seen_ids.add(comment_id)
        valid_rows.append(
            {
                "comment_id": comment_id,
                "post_id": post_id,
                "parent_id": "" if _is_missing(parent_raw) else str(parent_raw).strip(),
                "subreddit": subreddit,
                "country": country,
                "author": "" if _is_missing(author_val) else str(author_val).strip(),
                "body_raw": "" if _is_missing(body_raw_val) else str(body_raw_val),
                "body_clean": body_clean,
                "comment_score": _parse_int(record.get("comment_score"), default=0),
                "is_submitter": _parse_bool(record.get("is_submitter"), default=False),
                "created_utc": created_ts,
                "comment_date": created_ts.date(),
                "cleaned_at_utc": cleaned_ts,
                "sentiment_label": sentiment_label,
                "sentiment_score": sentiment_score,
                "polarity": polarity,
                "weighted_sentiment": weighted_sentiment,
                "model_name": model_name,
                "scored_at_utc": scored_ts,
            }
        )

    valid_df = _to_schema_df(valid_rows, SILVER_COMMENTS_SCORED_SCHEMA)
    quarantine_df = _to_schema_df(quarantine_rows, SILVER_QUARANTINE_SCHEMA)

    if not valid_df.empty:
        if valid_df["comment_id"].duplicated().any():
            raise DataQualityError("Duplicate comment_id found in validated silver_scored output.")
        if not valid_df["sentiment_label"].isin(VALID_SENTIMENT_LABELS).all():
            raise DataQualityError("Invalid sentiment_label found in silver_scored output.")
        if not valid_df["sentiment_score"].between(0.0, 1.0).all():
            raise DataQualityError("sentiment_score out of [0, 1] in silver_scored output.")
        if not valid_df["weighted_sentiment"].between(-1.0, 1.0).all():
            raise DataQualityError("weighted_sentiment out of [-1, 1] in silver_scored output.")

    return valid_df, quarantine_df


def validate_gold_country_daily(df: pd.DataFrame) -> None:
    """Validate Gold country_daily_sentiment invariants, raising DataQualityError on failure."""
    missing = sorted(_REQUIRED_GOLD_DAILY_COLS - set(df.columns))
    if missing:
        raise DataQualityError(f"Missing required gold columns: {', '.join(missing)}")

    if df.empty:
        return

    req_list = sorted(_REQUIRED_GOLD_DAILY_COLS)
    if df[req_list].isna().any().any():
        raise DataQualityError("Null value found in required gold country_daily columns.")

    if df.duplicated(subset=["country", "comment_date"]).any():
        raise DataQualityError("Duplicate (country, comment_date) key found in gold table.")

    if (df["comment_count"] <= 0).any():
        raise DataQualityError("comment_count must be strictly positive in gold table.")

    if not df["happiness_value"].between(-1.0, 1.0).all():
        raise DataQualityError("happiness_value must lie within [-1.0, 1.0].")

    for ratio_col in ("positive_ratio", "neutral_ratio", "negative_ratio"):
        if not df[ratio_col].between(0.0, 1.0).all():
            raise DataQualityError(f"{ratio_col} must lie within [0.0, 1.0].")

    ratio_sum = df["positive_ratio"] + df["neutral_ratio"] + df["negative_ratio"]
    if ((ratio_sum - 1.0).abs() > 1e-3).any():
        raise DataQualityError("Sentiment ratios must sum to 1.0 (+/- 1e-3).")
