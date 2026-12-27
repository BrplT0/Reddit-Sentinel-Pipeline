from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class DataPaths:
    """Canonical project-root-anchored paths for the Medallion data layout."""

    base_dir: Path

    @classmethod
    def from_root(
        cls,
        data_dir: str | Path = "data",
        project_root: Path = PROJECT_ROOT,
    ) -> DataPaths:
        raw_path = Path(data_dir)
        resolved = raw_path if raw_path.is_absolute() else (project_root / raw_path)
        return cls(base_dir=resolved)

    @property
    def bronze_dir(self) -> Path:
        return self.base_dir / "bronze"

    @property
    def bronze_subreddits(self) -> Path:
        return self.bronze_dir / "subreddits"

    @property
    def bronze_posts(self) -> Path:
        return self.bronze_dir / "posts"

    @property
    def bronze_comments(self) -> Path:
        return self.bronze_dir / "comments"

    @property
    def silver_dir(self) -> Path:
        return self.base_dir / "silver"

    @property
    def silver_comments_clean(self) -> Path:
        return self.silver_dir / "comments_clean"

    @property
    def silver_comments_scored(self) -> Path:
        return self.silver_dir / "comments_scored"

    @property
    def silver_quarantine(self) -> Path:
        return self.silver_dir / "quarantine"

    @property
    def gold_dir(self) -> Path:
        return self.base_dir / "gold"

    @property
    def gold_country_daily(self) -> Path:
        return self.gold_dir / "country_daily_sentiment.parquet"

    @property
    def gold_country_snapshot(self) -> Path:
        return self.gold_dir / "country_latest_snapshot.parquet"

    @property
    def gold_subreddit_daily(self) -> Path:
        return self.gold_dir / "subreddit_daily_stats.parquet"

    @property
    def state_dir(self) -> Path:
        return self.base_dir / "state"

    @property
    def subreddit_cache(self) -> Path:
        return self.state_dir / "subreddit_cache.parquet"

    @property
    def checkpoints_dir(self) -> Path:
        return self.state_dir / "checkpoints"

    @property
    def interchange_dir(self) -> Path:
        return self.base_dir / "interchange"

    @property
    def kaggle_upload_dir(self) -> Path:
        return self.interchange_dir / "kaggle_upload"

    @property
    def kaggle_kernel_dir(self) -> Path:
        return self.interchange_dir / "kaggle_kernel"

    @property
    def kaggle_download_dir(self) -> Path:
        return self.interchange_dir / "kaggle_download"

    @property
    def colab_dir(self) -> Path:
        return self.interchange_dir / "colab"

    @property
    def logs_dir(self) -> Path:
        return self.base_dir / "logs"

    def partition_dir(self, layer_dir: Path, date_str: str) -> Path:
        return layer_dir / f"date={date_str}"

    def ensure_dirs(self) -> None:
        """Create all Medallion, state, interchange, and log directories."""
        for path in (
            self.bronze_subreddits,
            self.bronze_posts,
            self.bronze_comments,
            self.silver_comments_clean,
            self.silver_comments_scored,
            self.silver_quarantine,
            self.gold_dir,
            self.checkpoints_dir,
            self.kaggle_upload_dir,
            self.kaggle_kernel_dir,
            self.kaggle_download_dir,
            self.colab_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def resolve_subreddits_csv(project_root: Path = PROJECT_ROOT) -> Path:
    """Return assets/subreddits.csv, seeding it atomically from the template if absent."""
    assets_dir = project_root / "assets"
    target = assets_dir / "subreddits.csv"
    if target.exists():
        return target

    template = assets_dir / "subreddits.csv.template"
    if not template.exists():
        raise FileNotFoundError(
            f"Neither {target} nor template {template} exists."
        )

    assets_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = assets_dir / f".subreddits.csv.{uuid4().hex}.tmp"
    try:
        shutil.copyfile(template, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
