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
    cat_series = df["category"].astype(str).str.strip().str.lower()
    if cat == "all":
        filtered = df[cat_series != "world"].copy()
        if logger is not None:
            logger.debug(
                "Filtered %d country subreddits for category 'all' (excluded 'world').",
                len(filtered),
            )
        return filtered
    filtered = df[cat_series == cat].copy()
    if logger is not None:
        logger.debug("Filtered %d subreddits for category '%s'.", len(filtered), cat)
    return filtered
