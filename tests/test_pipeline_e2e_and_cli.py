from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import main as cli_main
from src.core.paths import DataPaths
from src.core.settings import Settings
from src.pipeline.runner import format_duration, run_pipeline, validate_run_date
from src.pipeline.scheduler import compute_seconds_until_next_run
from src.storage.parquet_io import read_parquet_file

FIXED_NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


class _FakeCommentList:
    def __init__(self, comments):
        self._comments = comments

    def replace_more(self, limit=None):
        return []

    def list(self):
        return list(self._comments)


class _FakePost:
    def __init__(
        self,
        post_id: str,
        subreddit: str,
        title: str,
        num_comments: int,
        created_ts: float,
        comments,
    ):
        self.id = post_id
        self.subreddit = SimpleNamespace(display_name=subreddit)
        self.author = SimpleNamespace(name="author_one")
        self.title = title
        self.selftext = ""
        self.score = 100
        self.upvote_ratio = 0.95
        self.num_comments = num_comments
        self.over_18 = False
        self.permalink = f"/r/{subreddit}/comments/{post_id}/"
        self.created_utc = created_ts
        self.comments = _FakeCommentList(comments)


class _FakeSubreddit:
    def __init__(self, name: str, subscribers: int, posts: list[_FakePost]):
        self.display_name = name
        self.subscribers = subscribers
        self._posts = posts

    def top(self, time_filter: str = "week", limit: int = 150):
        return self._posts[:limit]

    def new(self, limit: int = 150):
        return self._posts[:limit]


class _FakeReddit:
    def __init__(self, subreddits: dict[str, _FakeSubreddit]):
        self._subreddits = subreddits
        self._posts = {
            post.id: post
            for sub in subreddits.values()
            for post in sub._posts
        }

    def subreddit(self, name: str):
        return self._subreddits[name.lower()]

    def submission(self, id: str):
        return self._posts[id]


def _make_fake_reddit() -> _FakeReddit:
    created_ts = datetime(2026, 12, 26, 15, 0, 0, tzinfo=UTC).timestamp()
    comments = [
        SimpleNamespace(
            id="c1",
            parent_id="t3_p1",
            author=SimpleNamespace(name="alice"),
            body="Really lovely day in Istanbul today! 😊",
            score=12,
            is_submitter=False,
            created_utc=created_ts,
        ),
        SimpleNamespace(
            id="c2",
            parent_id="t3_p1",
            author=SimpleNamespace(name="AutoModerator"),
            body="Please remember to follow subreddit rules.",
            score=1,
            is_submitter=False,
            created_utc=created_ts,
        ),
    ]
    post = _FakePost(
        post_id="p1",
        subreddit="turkey",
        title="Weekend thread",
        num_comments=25,
        created_ts=created_ts,
        comments=comments,
    )
    return _FakeReddit({"turkey": _FakeSubreddit("turkey", subscribers=250_000, posts=[post])})


def test_medallion_pipeline_end_to_end_and_idempotency(tmp_path: Path, caplog):
    assert format_duration(125.4) == "2m 05.4s"
    paths = DataPaths.from_root("data", project_root=tmp_path)
    settings = Settings(
        category="europe",
        comment_max_days=7,
        sub_approve_point=1000,
        comment_approve_point=10,
        post_limit=5,
        post_comment_approve_limit=5,
        comment_link_limit=0,
        device_type="cpu",
        model_name="roberta",
    )
    seed_df = pd.DataFrame(
        [{"subreddit": "turkey", "country": "Turkey", "category": "europe", "checked": False}]
    )
    logger = logging.getLogger("test_e2e_pipeline")
    reddit = _make_fake_reddit()

    def fake_scorer(delta_df, *, settings, logger, device_override):
        return pd.DataFrame(
            {
                "comment_id": delta_df["comment_id"].tolist(),
                "sentiment_label": ["POSITIVE"] * len(delta_df),
                "sentiment_score": [0.90] * len(delta_df),
                "polarity": [1.0] * len(delta_df),
                "weighted_sentiment": [0.90] * len(delta_df),
                "model_name": [settings.hf_model_id] * len(delta_df),
            }
        )

    with caplog.at_level(logging.INFO):
        res1 = run_pipeline(
            stage="all",
            run_date="2026-12-27",
            settings=settings,
            paths=paths,
            logger=logger,
            reddit=reddit,
            subreddits_df=seed_df,
            now_utc=FIXED_NOW,
            local_scorer_fn=fake_scorer,
        )

    assert res1.elapsed_seconds >= 0.0
    assert res1.bronze is not None and res1.bronze.new_comments == 2
    assert res1.bronze.elapsed_seconds >= 0.0
    assert res1.silver is not None
    assert res1.silver.elapsed_seconds >= 0.0
    assert res1.silver.clean.valid_clean_rows == 1
    assert res1.silver.clean.quarantined_rows == 1
    assert res1.silver.score.valid_scored_rows == 1
    assert res1.gold is not None and res1.gold.country_daily_rows == 1
    assert res1.gold.elapsed_seconds >= 0.0
    assert "PIPELINE EXECUTION SUMMARY" in caplog.text

    daily_df = read_parquet_file(paths.gold_country_daily)
    assert daily_df.loc[0, "country"] == "Turkey"
    assert daily_df.loc[0, "happiness_value"] == pytest.approx(0.90)
    assert int(daily_df.loc[0, "comment_count"]) == 1

    # Re-run full pipeline: idempotent (no new comments, noop scoring, Gold unchanged)
    res2 = run_pipeline(
        stage="all",
        run_date="2026-12-27",
        settings=settings,
        paths=paths,
        logger=logger,
        reddit=reddit,
        subreddits_df=seed_df,
        now_utc=FIXED_NOW,
        local_scorer_fn=fake_scorer,
    )
    assert res2.bronze is not None and res2.bronze.new_comments == 0
    assert res2.silver is not None and res2.silver.score.backend_used == "noop"
    assert res2.gold is not None and res2.gold.country_daily_rows == 1
    assert read_parquet_file(paths.gold_country_daily).loc[0, "happiness_value"] == pytest.approx(
        0.90
    )


def test_cli_offline_stages_skip_reddit_and_validate_date(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    config_path = tmp_path / "config.ini"
    config_path.write_text(
        f"[storage]\ndata_dir = {data_dir.as_posix()}\nparquet_compression = zstd\n",
        encoding="utf-8",
    )

    def _fail_connect(_logger):
        raise AssertionError("connect_reddit must not be called for offline stages")

    monkeypatch.setattr("src.pipeline.runner.connect_reddit", _fail_connect)

    rc_gold = cli_main.main(
        ["--stage", "gold", "--date", "2026-12-27", "--config", str(config_path)]
    )
    assert rc_gold == 0

    rc_silver = cli_main.main(
        ["--stage", "silver", "--date", "2026-12-27", "--config", str(config_path)]
    )
    assert rc_silver == 0

    rc_bad_date = cli_main.main(
        ["--stage", "gold", "--date", "not-a-date", "--config", str(config_path)]
    )
    assert rc_bad_date == 1

    with pytest.raises(ValueError):
        validate_run_date("2026-13-01")


def test_scheduler_compute_seconds_until_next_run():
    # Monday 2026-12-28 01:00 UTC -> Tuesday 2026-12-29 02:00 UTC (25 hours)
    monday = datetime(2026, 12, 28, 1, 0, 0, tzinfo=UTC)
    assert compute_seconds_until_next_run(monday, target_weekday=1, target_hour=2) == pytest.approx(
        25 * 3600
    )

    # Tuesday 2026-12-29 02:00 UTC (exact match) -> wraps to next Tuesday (7 days)
    exact_tuesday = datetime(2026, 12, 29, 2, 0, 0, tzinfo=UTC)
    assert compute_seconds_until_next_run(
        exact_tuesday, target_weekday=1, target_hour=2
    ) == pytest.approx(7 * 24 * 3600)
