from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _normalize_compression(compression: str) -> str:
    codec = compression.strip().lower()
    if codec == "none":
        return "NONE"
    return codec.upper()


def atomic_write_parquet(
    df: pd.DataFrame,
    target_path: Path | str,
    compression: str = "zstd",
    schema: pa.Schema | None = None,
) -> Path:
    """Write a DataFrame to Parquet atomically via sibling temp file and os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid4().hex}.tmp"
    codec = _normalize_compression(compression)

    try:
        table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        pq.write_table(table, tmp_path, compression=codec)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return target


def write_partitioned_parquet(
    df: pd.DataFrame,
    dataset_dir: Path | str,
    date_str: str,
    filename: str = "data.parquet",
    compression: str = "zstd",
    schema: pa.Schema | None = None,
) -> Path:
    """Write a Hive-partitioned Parquet file under <dataset_dir>/date=<date_str>/<filename>."""
    partition_path = Path(dataset_dir) / f"date={date_str}" / filename
    return atomic_write_parquet(df, partition_path, compression=compression, schema=schema)


def read_parquet_file(path: Path | str) -> pd.DataFrame:
    """Read a single Parquet file into a pandas DataFrame."""
    return pq.read_table(Path(path)).to_pandas()


def list_parquet_files(dataset_dir: Path | str) -> list[Path]:
    """Return sorted Parquet files under dataset_dir, skipping hidden/temp entries."""
    root = Path(dataset_dir)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*.parquet")
        if path.is_file() and not path.name.startswith(".")
    )
