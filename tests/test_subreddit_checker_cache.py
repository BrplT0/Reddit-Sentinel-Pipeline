import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from prawcore.exceptions import Forbidden

from src.checkers.check_subreddits import validate_subreddits
from src.core.paths import DataPaths
from src.core.settings import Settings
from src.storage.duckdb_store import query_dataset


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self.text = f"HTTP {status_code}"


class _FakePost:
    def __init__(self, created_utc: float, num_comments: int) -> None:
        self.created_utc = created_utc
        self.num_comments = num_comments


class _FakeSubreddit:
    def __init__(self, name: str, subscribers: int, posts: list[_FakePost]) -> None:
        self.display_name = name
        self.subscribers = subscribers
        self._posts = posts

    def new(self, limit: int | None = None):
        items = self._posts if limit is None else self._posts[:limit]
        return iter(items)


class _FakeReddit:
    def __init__(self, subs: dict[str, _FakeSubreddit | Exception]) -> None:
        self._subs = subs
        self.lookup_calls: list[str] = []

    def subreddit(self, name: str):
        self.lookup_calls.append(name)
        item = self._subs[name]
        if isinstance(item, Exception):
            raise item
        return item


def test_subreddit_checker_uses_ttl_cache_and_writes_bronze(tmp_path: Path):
    logger = logging.getLogger("test_sub_cache")
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    recent_ts = (now - timedelta(days=1)).timestamp()

    fake_reddit = _FakeReddit(
        {
            "turkey": _FakeSubreddit("turkey", 500_000, [_FakePost(recent_ts, 1200)]),
            "smallcountry": _FakeSubreddit("smallcountry", 5_000, [_FakePost(recent_ts, 50)]),
            "private": Forbidden(_FakeResponse(403)),
        }
    )

    seed_df = pd.DataFrame(
        [
            {"subreddit": "turkey", "country": "Turkey", "category": "europe"},
            {"subreddit": "smallcountry", "country": "Smallland", "category": "europe"},
            {"subreddit": "private", "country": "Privateland", "category": "europe"},
        ]
    )
    settings = Settings(
        category="europe",
        subreddit_cache_ttl_days=7,
        sub_approve_point=100_000,
        comment_approve_point=1_000,
        comment_max_days=7,
    )
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()

    # Run 1: misses cache, calls Reddit API
    df1, hits1 = validate_subreddits(
        seed_df,
        reddit=fake_reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=now,
        sleep_fn=lambda _: None,
    )
    assert hits1 == 0
    assert len(fake_reddit.lookup_calls) == 3
    assert df1.set_index("subreddit")["approved"].to_dict() == {
        "turkey": True,
        "smallcountry": False,
        "private": False,
    }
    assert paths.subreddit_cache.exists()
    bronze_subs = query_dataset(paths.bronze_subreddits)
    assert len(bronze_subs) == 3

    # Run 2: 2 days later (inside 7-day TTL) -> 0 API calls
    fake_reddit.lookup_calls.clear()
    df2, hits2 = validate_subreddits(
        seed_df,
        reddit=fake_reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-29",
        now_utc=now + timedelta(days=2),
        sleep_fn=lambda _: None,
    )
    assert hits2 == 3
    assert fake_reddit.lookup_calls == []
    assert df2.set_index("subreddit")["approved"].to_dict()["turkey"] is True

    # Run 3: 8 days later (past 7-day TTL) -> refreshes from Reddit API
    fake_reddit.lookup_calls.clear()
    _, hits3 = validate_subreddits(
        seed_df,
        reddit=fake_reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2027-01-04",
        now_utc=now + timedelta(days=8),
        sleep_fn=lambda _: None,
    )
    assert hits3 == 0
    assert len(fake_reddit.lookup_calls) == 3


def test_filter_subreddit_all_excludes_world_but_explicit_world_keeps_it():
    from src.checkers.filter_subreddits import filter_subreddit

    df = pd.DataFrame(
        [
            {"subreddit": "worldnews", "country": "World", "category": "world"},
            {"subreddit": "turkey", "country": "Turkey", "category": "europe"},
            {"subreddit": "japan", "country": "Japan", "category": "asia"},
        ]
    )

    all_df = filter_subreddit(df, None, "all")
    assert set(all_df["subreddit"]) == {"turkey", "japan"}

    world_df = filter_subreddit(df, None, "world")
    assert world_df["subreddit"].tolist() == ["worldnews"]
