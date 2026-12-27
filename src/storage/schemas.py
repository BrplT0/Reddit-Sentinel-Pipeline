from __future__ import annotations

import pandas as pd
import pyarrow as pa

SUBREDDIT_CATALOG_SCHEMA = pa.schema(
    [
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("category", pa.string()),
        ("checked", pa.bool_()),
        ("active", pa.bool_()),
        ("subscribers", pa.int64()),
        ("enough_subscribers", pa.bool_()),
        ("comments_last_week", pa.int64()),
        ("enough_comments", pa.bool_()),
        ("approved", pa.bool_()),
        ("checked_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

BRONZE_POSTS_SCHEMA = pa.schema(
    [
        ("post_id", pa.string()),
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("category", pa.string()),
        ("author", pa.string()),
        ("title_raw", pa.string()),
        ("selftext_raw", pa.string()),
        ("score", pa.int64()),
        ("upvote_ratio", pa.float64()),
        ("num_comments", pa.int64()),
        ("over_18", pa.bool_()),
        ("permalink", pa.string()),
        ("created_utc", pa.timestamp("us", tz="UTC")),
        ("ingested_at_utc", pa.timestamp("us", tz="UTC")),
        ("approved", pa.bool_()),
    ]
)

BRONZE_COMMENTS_SCHEMA = pa.schema(
    [
        ("comment_id", pa.string()),
        ("post_id", pa.string()),
        ("parent_id", pa.string()),
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("author", pa.string()),
        ("body_raw", pa.string()),
        ("score", pa.int64()),
        ("is_submitter", pa.bool_()),
        ("created_utc", pa.timestamp("us", tz="UTC")),
        ("ingested_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

SILVER_COMMENTS_CLEAN_SCHEMA = pa.schema(
    [
        ("comment_id", pa.string()),
        ("post_id", pa.string()),
        ("parent_id", pa.string()),
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("author", pa.string()),
        ("body_raw", pa.string()),
        ("body_clean", pa.string()),
        ("comment_score", pa.int64()),
        ("is_submitter", pa.bool_()),
        ("created_utc", pa.timestamp("us", tz="UTC")),
        ("comment_date", pa.date32()),
        ("cleaned_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

SILVER_COMMENTS_SCORED_SCHEMA = pa.schema(
    [
        ("comment_id", pa.string()),
        ("post_id", pa.string()),
        ("parent_id", pa.string()),
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("author", pa.string()),
        ("body_raw", pa.string()),
        ("body_clean", pa.string()),
        ("comment_score", pa.int64()),
        ("is_submitter", pa.bool_()),
        ("created_utc", pa.timestamp("us", tz="UTC")),
        ("comment_date", pa.date32()),
        ("cleaned_at_utc", pa.timestamp("us", tz="UTC")),
        ("sentiment_label", pa.string()),
        ("sentiment_score", pa.float64()),
        ("polarity", pa.float64()),
        ("weighted_sentiment", pa.float64()),
        ("model_name", pa.string()),
        ("scored_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

SILVER_QUARANTINE_SCHEMA = pa.schema(
    [
        ("comment_id", pa.string()),
        ("post_id", pa.string()),
        ("subreddit", pa.string()),
        ("country", pa.string()),
        ("stage", pa.string()),
        ("reason", pa.string()),
        ("raw_payload", pa.string()),
        ("quarantined_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

GOLD_COUNTRY_DAILY_SCHEMA = pa.schema(
    [
        ("country", pa.string()),
        ("comment_date", pa.date32()),
        ("comment_count", pa.int64()),
        ("subreddit_count", pa.int64()),
        ("post_count", pa.int64()),
        ("happiness_value", pa.float64()),
        ("avg_polarity", pa.float64()),
        ("avg_confidence", pa.float64()),
        ("positive_count", pa.int64()),
        ("neutral_count", pa.int64()),
        ("negative_count", pa.int64()),
        ("positive_ratio", pa.float64()),
        ("neutral_ratio", pa.float64()),
        ("negative_ratio", pa.float64()),
        ("updated_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

GOLD_COUNTRY_SNAPSHOT_SCHEMA = pa.schema(
    [
        ("country", pa.string()),
        ("comment_date", pa.date32()),
        ("comment_count", pa.int64()),
        ("subreddit_count", pa.int64()),
        ("post_count", pa.int64()),
        ("happiness_value", pa.float64()),
        ("previous_happiness_value", pa.float64()),
        ("happiness_delta", pa.float64()),
        ("avg_polarity", pa.float64()),
        ("avg_confidence", pa.float64()),
        ("positive_count", pa.int64()),
        ("neutral_count", pa.int64()),
        ("negative_count", pa.int64()),
        ("positive_ratio", pa.float64()),
        ("neutral_ratio", pa.float64()),
        ("negative_ratio", pa.float64()),
        ("updated_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)

GOLD_SUBREDDIT_DAILY_SCHEMA = pa.schema(
    [
        ("country", pa.string()),
        ("subreddit", pa.string()),
        ("comment_date", pa.date32()),
        ("comment_count", pa.int64()),
        ("post_count", pa.int64()),
        ("happiness_value", pa.float64()),
        ("avg_polarity", pa.float64()),
        ("avg_confidence", pa.float64()),
        ("positive_count", pa.int64()),
        ("neutral_count", pa.int64()),
        ("negative_count", pa.int64()),
        ("positive_ratio", pa.float64()),
        ("neutral_ratio", pa.float64()),
        ("negative_ratio", pa.float64()),
        ("updated_at_utc", pa.timestamp("us", tz="UTC")),
    ]
)


def empty_dataframe(schema: pa.Schema) -> pd.DataFrame:
    """Create an empty pandas DataFrame matching the given PyArrow schema."""
    return pa.Table.from_pylist([], schema=schema).to_pandas()
