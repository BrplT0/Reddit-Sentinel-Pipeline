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


def empty_dataframe(schema: pa.Schema) -> pd.DataFrame:
    """Create an empty pandas DataFrame matching the given PyArrow schema."""
    return pa.Table.from_pylist([], schema=schema).to_pandas()
