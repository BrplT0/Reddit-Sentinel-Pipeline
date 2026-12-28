import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from praw.models import MoreComments
from prawcore.exceptions import TooManyRequests

from src.core.paths import DataPaths
from src.core.settings import Settings
from src.pipeline.bronze import run_bronze_stage
from src.scrapers.comment_scraper import scrape_comments_bronze
from src.scrapers.subreddit_scraper import scrape_posts_bronze
from src.storage.checkpoints import CheckpointStore
from src.storage.duckdb_store import query_dataset


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.text = f"HTTP {status_code}"


class _FakeCommentForest:
    def __init__(self, items, fail_once: Exception | None = None) -> None:
        self._items = items
        self._fail_once = fail_once
        self._failed = False

    def replace_more(self, limit=None) -> None:
        if self._fail_once is not None and not self._failed:
            self._failed = True
            raise self._fail_once

    def list(self):
        return list(self._items)


class _FakeSubmission:
    def __init__(self, post_id: str, comments, fail_once: Exception | None = None) -> None:
        self.id = post_id
        self.comments = _FakeCommentForest(comments, fail_once=fail_once)


class _FakePost:
    def __init__(
        self,
        post_id: str,
        title: str,
        selftext: str,
        num_comments: int,
        created_utc: float,
    ) -> None:
        self.id = post_id
        self.author = SimpleNamespace(name="op_user")
        self.title = title
        self.selftext = selftext
        self.score = 100
        self.upvote_ratio = 0.92
        self.num_comments = num_comments
        self.over_18 = False
        self.permalink = f"/r/turkey/comments/{post_id}/slug/"
        self.created_utc = created_utc


class _FakeSubreddit:
    def __init__(self, name: str, subscribers: int, posts: list[_FakePost]) -> None:
        self.display_name = name
        self.subscribers = subscribers
        self._posts = posts

    def new(self, limit: int | None = None):
        return iter(self._posts if limit is None else self._posts[:limit])


class _FakeReddit:
    def __init__(self, subreddits: dict[str, _FakeSubreddit], submissions: dict) -> None:
        self._subreddits = subreddits
        self._submissions = submissions
        self.submission_calls: list[str] = []

    def subreddit(self, name: str):
        return self._subreddits[name]

    def submission(self, id: str):
        self.submission_calls.append(id)
        item = self._submissions[id]
        if callable(item):
            return item()
        return item


def _make_comment(comment_id: str, body: str, created_utc: float, author: str = "alice"):
    return SimpleNamespace(
        id=comment_id,
        parent_id="t3_p1",
        author=SimpleNamespace(name=author) if author else None,
        body=body,
        score=5,
        is_submitter=False,
        created_utc=created_utc,
    )


def test_lossless_raw_text_and_more_comments_ignored(tmp_path: Path):
    logger = logging.getLogger("test_bronze")
    now = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
    created_dt = now - timedelta(hours=3)
    ts = created_dt.timestamp()

    raw_title = 'Why?! "Türkiye" 🇹🇷\nLine2'
    raw_body = 'Line 1\n"Quote" 😊?! https://example.com'

    more = MoreComments(reddit=None, _data={"count": 5, "children": [], "id": "m1"})
    reddit = _FakeReddit(
        subreddits={
            "turkey": _FakeSubreddit(
                "turkey",
                300_000,
                [_FakePost("p1", raw_title, "Body\nwith newline", 60, ts)],
            )
        },
        submissions={
            "p1": _FakeSubmission("p1", [_make_comment("c1", raw_body, ts), more]),
        },
    )
    settings = Settings(
        category="europe",
        sub_approve_point=100_000,
        comment_approve_point=10,
        post_comment_approve_limit=50,
    )
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()

    subs_df = pd.DataFrame(
        [{"subreddit": "turkey", "country": "Turkey", "category": "europe", "approved": True}]
    )
    posts_df = scrape_posts_bronze(
        subs_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=now,
    )
    assert posts_df.loc[0, "title_raw"] == raw_title
    assert posts_df.loc[0, "selftext_raw"] == "Body\nwith newline"
    assert abs((posts_df.loc[0, "created_utc"].to_pydatetime() - created_dt).total_seconds()) < 1

    comments_df, skipped = scrape_comments_bronze(
        posts_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=now,
    )
    assert skipped == 0
    assert len(comments_df) == 1
    assert comments_df.loc[0, "body_raw"] == raw_body


def test_429_retry_and_crash_resume_checkpointing(tmp_path: Path):
    logger = logging.getLogger("test_bronze")
    now = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
    ts = (now - timedelta(hours=2)).timestamp()

    sleeps: list[float] = []
    posts_df = pd.DataFrame(
        [
            {
                "post_id": "p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "num_comments": 60,
                "approved": True,
            },
            {
                "post_id": "p2",
                "subreddit": "turkey",
                "country": "Turkey",
                "num_comments": 65,
                "approved": True,
            },
        ]
    )

    p2_attempts = {"n": 0}

    def p2_factory():
        p2_attempts["n"] += 1
        if p2_attempts["n"] == 1:
            raise RuntimeError("simulated network crash")
        return _FakeSubmission("p2", [_make_comment("c2", "Hello from p2!", ts)])

    reddit = _FakeReddit(
        subreddits={},
        submissions={
            "p1": _FakeSubmission(
                "p1",
                [_make_comment("c1", "Recovered after 429!", ts)],
                fail_once=TooManyRequests(_FakeResponse(429, {"Retry-After": "3"})),
            ),
            "p2": p2_factory,
        },
    )
    settings = Settings(checkpoint_batch_size=1, max_retries=2)
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    cp = CheckpointStore(paths.checkpoints_dir)

    # Run 1: p1 hits 429 then recovers & checkpoints; p2 fails and stays uncheckpointed.
    new_df_1, skipped_1 = scrape_comments_bronze(
        posts_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        checkpoints=cp,
        run_date="2026-12-27",
        now_utc=now,
        sleep_fn=sleeps.append,
    )
    assert len(new_df_1) == 1
    assert skipped_1 == 0
    assert len(sleeps) == 1
    assert cp.is_completed("bronze_comments", "2026-12-27", "p1")
    assert not cp.is_completed("bronze_comments", "2026-12-27", "p2")

    # Run 2: skips p1 completely, completes p2.
    reddit.submission_calls.clear()
    new_df_2, skipped_2 = scrape_comments_bronze(
        posts_df,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        checkpoints=cp,
        run_date="2026-12-27",
        now_utc=now,
        sleep_fn=sleeps.append,
    )
    assert skipped_2 == 1
    assert reddit.submission_calls == ["p2"]
    assert new_df_2["comment_id"].tolist() == ["c2"]

    stored = query_dataset(paths.bronze_comments)
    assert set(stored["comment_id"]) == {"c1", "c2"}


def test_cross_run_watermark_and_comment_dedup(tmp_path: Path):
    logger = logging.getLogger("test_bronze")
    now = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
    ts = (now - timedelta(hours=1)).timestamp()

    posts_day1 = pd.DataFrame(
        [
            {
                "post_id": "p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "num_comments": 60,
                "approved": True,
            },
            {
                "post_id": "p2",
                "subreddit": "turkey",
                "country": "Turkey",
                "num_comments": 60,
                "approved": True,
            },
        ]
    )
    reddit = _FakeReddit(
        subreddits={},
        submissions={
            "p1": _FakeSubmission("p1", [_make_comment("c1", "Old 1", ts)]),
            "p2": _FakeSubmission("p2", [_make_comment("c2", "Old 2", ts)]),
        },
    )
    settings = Settings(checkpoint_batch_size=10)
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()

    df1, _ = scrape_comments_bronze(
        posts_day1,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        now_utc=now,
    )
    assert set(df1["comment_id"]) == {"c1", "c2"}

    # Day 2: p1 unchanged (skipped via watermark), p2 gained new comments c3, c4.
    posts_day2 = posts_day1.copy()
    posts_day2.loc[posts_day2["post_id"] == "p2", "num_comments"] = 62
    reddit._submissions["p2"] = _FakeSubmission(
        "p2",
        [
            _make_comment("c2", "Old 2", ts),
            _make_comment("c3", "New 3", ts),
            _make_comment("c4", "New 4", ts),
        ],
    )
    reddit.submission_calls.clear()

    df2, skipped2 = scrape_comments_bronze(
        posts_day2,
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-28",
        now_utc=now + timedelta(days=1),
    )
    assert skipped2 == 1
    assert reddit.submission_calls == ["p2"]
    assert set(df2["comment_id"]) == {"c3", "c4"}

    all_bronze = query_dataset(paths.bronze_comments)
    assert len(all_bronze) == all_bronze["comment_id"].nunique() == 4


def test_run_bronze_stage_end_to_end(tmp_path: Path):
    logger = logging.getLogger("test_bronze_stage")
    now = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
    ts = (now - timedelta(hours=1)).timestamp()

    reddit = _FakeReddit(
        subreddits={
            "france": _FakeSubreddit(
                "france",
                400_000,
                [_FakePost("pf1", "Bonjour!", "Super journée!", 80, ts)],
            )
        },
        submissions={
            "pf1": _FakeSubmission("pf1", [_make_comment("cf1", "Très bien 😊", ts)]),
        },
    )
    seed_df = pd.DataFrame(
        [{"subreddit": "france", "country": "France", "category": "europe"}]
    )
    settings = Settings(
        category="europe",
        sub_approve_point=100_000,
        comment_approve_point=50,
        post_comment_approve_limit=50,
    )
    paths = DataPaths.from_root("data", project_root=tmp_path)

    summary = run_bronze_stage(
        reddit=reddit,
        logger=logger,
        settings=settings,
        paths=paths,
        run_date="2026-12-27",
        subreddits_df=seed_df,
        now_utc=now,
        sleep_fn=lambda _: None,
    )
    assert summary.approved_subreddits == 1
    assert summary.posts_scraped == 1
    assert summary.approved_posts == 1
    assert summary.new_comments == 1
    assert not query_dataset(paths.bronze_subreddits).empty
    assert not query_dataset(paths.bronze_posts).empty
    assert not query_dataset(paths.bronze_comments).empty
