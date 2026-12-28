from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import pandas as pd

from src.storage.parquet_io import list_parquet_files


def parquet_glob(dataset_dir: Path | str) -> str | None:
    """Return a recursive glob string if dataset_dir contains any Parquet files."""
    if not list_parquet_files(dataset_dir):
        return None
    return (Path(dataset_dir) / "**" / "*.parquet").as_posix()


def query_dataset(
    dataset_dir: Path | str,
    where_sql: str = "",
    params: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Query a Hive-partitioned Parquet directory via in-memory DuckDB."""
    glob_pattern = parquet_glob(dataset_dir)
    if glob_pattern is None:
        return pd.DataFrame()

    sql = "SELECT * FROM read_parquet(?, hive_partitioning=true, union_by_name=true)"
    query_params: list[Any] = [glob_pattern]
    if where_sql.strip():
        sql = f"{sql} WHERE {where_sql}"
        if params:
            query_params.extend(params)

    con = duckdb.connect(":memory:")
    try:
        return con.execute(sql, query_params).df()
    finally:
        con.close()


def atomic_duckdb_to_parquet(
    con: duckdb.DuckDBPyConnection,
    select_sql: str,
    target_path: Path | str,
    compression: str = "zstd",
) -> Path:
    """Materialize a DuckDB SQL query to Parquet atomically via temp file and os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid4().hex}.tmp.parquet"
    codec = compression.strip().upper()
    if codec == "NONE":
        codec = "UNCOMPRESSED"

    tmp_escaped = tmp_path.as_posix().replace("'", "''")
    try:
        con.execute(
            f"COPY ({select_sql}) TO '{tmp_escaped}' (FORMAT PARQUET, COMPRESSION {codec})"
        )
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return target
