from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pytest

from src.storage.duckdb_store import atomic_duckdb_to_parquet, query_dataset
from src.storage.parquet_io import (
    atomic_write_parquet,
    read_parquet_file,
    write_partitioned_parquet,
)


def test_atomic_write_parquet_unicode_roundtrip(tmp_path: Path):
    target = tmp_path / "comments.parquet"
    df = pd.DataFrame(
        {
            "comment_id": ["c1", "c2"],
            "body_raw": ["Türkiye harika! 😊", "Berlin weather is cold ❄️"],
            "score": [12, -3],
        }
    )

    written = atomic_write_parquet(df, target, compression="zstd")
    assert written == target
    assert target.exists()
    assert not list(tmp_path.glob("*.tmp"))

    loaded = read_parquet_file(target)
    pd.testing.assert_frame_equal(loaded, df)


def test_atomic_write_parquet_preserves_existing_file_on_error(tmp_path: Path):
    target = tmp_path / "safe.parquet"
    original = pd.DataFrame({"comment_id": ["c1"], "score": [10]})
    atomic_write_parquet(original, target)

    bad_df = pd.DataFrame({"comment_id": ["c2"], "score": ["not-an-int"]})
    strict_schema = pa.schema([("comment_id", pa.string()), ("score", pa.int64())])

    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        atomic_write_parquet(bad_df, target, schema=strict_schema)

    loaded = read_parquet_file(target)
    pd.testing.assert_frame_equal(loaded, original)
    assert not list(tmp_path.glob("*.tmp"))


def test_hive_partitioned_query_dataset_and_empty_dir(tmp_path: Path):
    empty_dir = tmp_path / "empty_layer"
    assert query_dataset(empty_dir).empty

    dataset_dir = tmp_path / "bronze" / "comments"
    write_partitioned_parquet(
        pd.DataFrame({"comment_id": ["c1"], "country": ["Turkey"]}),
        dataset_dir,
        "2026-12-26",
    )
    write_partitioned_parquet(
        pd.DataFrame({"comment_id": ["c2"], "country": ["Germany"]}),
        dataset_dir,
        "2026-12-27",
    )

    all_rows = query_dataset(dataset_dir)
    assert set(all_rows["comment_id"]) == {"c1", "c2"}
    assert "date" in all_rows.columns

    filtered = query_dataset(dataset_dir, where_sql="country = ?", params=["Germany"])
    assert filtered["comment_id"].tolist() == ["c2"]


def test_atomic_duckdb_to_parquet(tmp_path: Path):
    target = tmp_path / "gold" / "summary.parquet"
    con = duckdb.connect(":memory:")
    try:
        atomic_duckdb_to_parquet(
            con,
            "SELECT 'France' AS country, 42 AS comment_count, 0.25 AS happiness_value",
            target,
            compression="zstd",
        )
    finally:
        con.close()

    assert target.exists()
    assert not list(target.parent.glob("*.tmp*"))
    df = read_parquet_file(target)
    assert df.loc[0, "country"] == "France"
    assert df.loc[0, "comment_count"] == 42
