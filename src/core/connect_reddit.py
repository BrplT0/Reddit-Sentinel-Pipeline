from __future__ import annotations

import logging

import praw
from dotenv import load_dotenv

from src.core.settings import RedditCredentials


def connect_reddit(logger: logging.Logger, ratelimit_seconds: int = 300) -> praw.Reddit:
    """Load and validate Reddit credentials from environment, then create a PRAW client."""
    load_dotenv()
    creds = RedditCredentials.from_env()
    reddit = praw.Reddit(
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        user_agent=creds.user_agent,
        ratelimit_seconds=ratelimit_seconds,
        check_for_updates=False,
    )
    logger.info("Connected to Reddit API.")
    return reddit
