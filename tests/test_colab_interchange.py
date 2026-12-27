from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

import main as cli_main
from src.analyzers.kaggle_kernel_template import DELTA_INPUT_FILENAME, SCORED_OUTPUT_FILENAME
from src.core.paths import DataPaths
from src.storage.parquet_io import (
    atomic_write_parquet,
    read_parquet_file,
    write_partitioned_parquet,
)
from src.storage.schemas import BRONZE_COMMENTS_SCHEMA

FIXED_TS = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


def test_colab_export_import_cli_roundtrip_and_noop(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    paths = DataPaths.from_root(data_dir)
    paths.ensure_dirs()

    config_path = tmp_path / "config.ini"
    config_path.write_text(
        f"[storage]\ndata_dir = {data_dir.as_posix()}\nparquet_compression = zstd\n"
        "[analysis]\nmodel_name = roberta\nmin_comment_length = 10\n",
        encoding="utf-8",
    )

    def _fail_connect(_logger):
        raise AssertionError("connect_reddit must not be called for colab-export/import")

    monkeypatch.setattr("src.pipeline.runner.connect_reddit", _fail_connect)

    bronze_df = pd.DataFrame(
        [
            {
                "comment_id": "c1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "alice",
                "body_raw": "Harika bir haber! 😊",
                "score": 10,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "ingested_at_utc": FIXED_TS,
            },
            {
                "comment_id": "c2",
                "post_id": "p2",
                "parent_id": "t3_p2",
                "subreddit": "germany",
                "country": "Germany",
                "author": "bob",
                "body_raw": "Schönes Wochenende aus Berlin!",
                "score": 7,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "ingested_at_utc": FIXED_TS,
            },
        ]
    )
    write_partitioned_parquet(
        bronze_df,
        paths.bronze_comments,
        "2026-12-27",
        filename="batch_0001.parquet",
        schema=BRONZE_COMMENTS_SCHEMA,
    )

    rc_exp = cli_main.main(
        ["--stage", "colab-export", "--date", "2026-12-27", "--config", str(config_path)]
    )
    assert rc_exp == 0

    delta_path = paths.colab_dir / DELTA_INPUT_FILENAME
    assert delta_path.exists()
    delta_df = read_parquet_file(delta_path)
    assert list(delta_df.columns) == ["comment_id", "body_clean"]
    assert set(delta_df["comment_id"]) == {"c1", "c2"}

    scored_input = paths.colab_dir / SCORED_OUTPUT_FILENAME
    scored_payload = pd.DataFrame(
        [
            {
                "comment_id": "c1",
                "sentiment_label": "POSITIVE",
                "sentiment_score": 0.92,
                "polarity": 1.0,
                "weighted_sentiment": 0.92,
                "model_name": "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            },
            {
                "comment_id": "c2",
                "sentiment_label": "POSITIVE",
                "sentiment_score": 0.80,
                "polarity": 1.0,
                "weighted_sentiment": 0.80,
                "model_name": "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            },
        ]
    )
    atomic_write_parquet(scored_payload, scored_input, compression="zstd")

    rc_imp = cli_main.main(
        [
            "--stage",
            "colab-import",
            "--date",
            "2026-12-27",
            "--config",
            str(config_path),
            "--scored-parquet",
            str(scored_input),
        ]
    )
    assert rc_imp == 0

    assert paths.gold_country_daily.exists()
    assert paths.gold_country_snapshot.exists()
    assert paths.gold_subreddit_daily.exists()
    snap_df = read_parquet_file(paths.gold_country_snapshot)
    assert set(snap_df["country"]) == {"Turkey", "Germany"}

    # Re-running colab-export after import produces 0 unscored rows and clears delta file.
    rc_exp2 = cli_main.main(
        ["--stage", "colab-export", "--date", "2026-12-27", "--config", str(config_path)]
    )
    assert rc_exp2 == 0
    assert not delta_path.exists()


def test_colab_notebook_is_valid_nbformat4_and_pure_python_cells():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_gpu_pipeline.ipynb"
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    data = json.loads(raw)

    assert data["nbformat"] == 4
    cells = data["cells"]
    assert len(cells) >= 6

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells, start=1):
        source = "".join(cell.get("source", []))
        ast.parse(source, filename=f"colab_cell_{idx}.py")

    assert "KGAT_" not in raw
