from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd


def filter_subreddit(
    subreddits: pd.DataFrame | str | Path,
    logger: logging.Logger | None,
    category: str,
) -> pd.DataFrame:
    """Filter the subreddit catalog by geographic category (case-insensitive)."""
    df = pd.read_csv(subreddits) if isinstance(subreddits, (str, Path)) else subreddits
    cat = category.strip().lower()
    if cat == "all":
        return df.copy()
    filtered = df[df["category"].astype(str).str.strip().str.lower() == cat].copy()
    if logger is not None:
        logger.debug("Filtered %d subreddits for category '%s'.", len(filtered), cat)
    return filtered
