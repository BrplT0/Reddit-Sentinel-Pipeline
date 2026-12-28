from __future__ import annotations

import html
import re
from typing import Any

import pandas as pd

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^\s)]+\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_LINE_BREAK_RE = re.compile(r"[\r\n\t\u2028\u2029]+")
# Remove ASCII control chars and directional/BOM/zero-width space markers while
# preserving \u200c (ZWNJ) and \u200d (ZWJ) so compound emojis and scripts stay intact.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200e\u200f\ufeff]")
_EDGE_INVISIBLE_RE = re.compile(r"^[\s\u200b-\u200f\ufeff]+|[\s\u200b-\u200f\ufeff]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")

_DELETED_BODIES: frozenset[str] = frozenset(
    {
        "[deleted]",
        "[removed]",
        "[ deleted ]",
        "[ removed ]",
        "[removed by reddit]",
    }
)

_KNOWN_BOT_OR_PLACEHOLDER_AUTHORS: frozenset[str] = frozenset(
    {
        "automoderator",
        "[deleted]",
        "[removed]",
        "deleted_user",
        "unknown_user_fill",
        "none",
        "remindmebot",
        "sneakpeekbot",
        "savevideobot",
        "savevidebot",
        "wikisummarizerbot",
        "haikubot",
        "repostsleuthbot",
        "totesmessenger",
        "qualityvote",
        "floodassistant",
    }
)

# Match standalone "bot" or explicit "_bot" / "-bot" suffix to avoid false
# positives on normal human usernames such as "robot", "talbot", or "abbott".
_BOT_SUFFIX_RE = re.compile(r"(?:^|[_\-])bot$")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def clean_comment_body(text: str | None) -> str:
    """Lightly clean comment text for multilingual transformer sentiment models.

    Strips HTML entities, markdown link targets, raw URLs, and control characters
    while preserving emojis (including ZWJ sequences), punctuation, casing, digits,
    and all multilingual scripts.
    """
    if _is_missing(text):
        return ""

    cleaned = html.unescape(str(text))
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _LINE_BREAK_RE.sub(" ", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _EDGE_INVISIBLE_RE.sub("", cleaned)
    return cleaned.strip()


def is_bot_or_deleted(author: str | None, body_raw: str | None) -> tuple[bool, str]:
    """Return (True, reason) when a comment comes from a bot or deleted/empty entry."""
    if _is_missing(body_raw):
        return True, "empty_body"

    unescaped_body = html.unescape(str(body_raw)).strip()
    if not unescaped_body:
        return True, "empty_body"

    normalized_body = _MULTI_SPACE_RE.sub(" ", unescaped_body.lower())
    if normalized_body in _DELETED_BODIES:
        return True, "deleted_or_removed_body"

    if _is_missing(author):
        return True, "bot_or_deleted_author"

    normalized_author = str(author).strip().lower()
    if not normalized_author:
        return True, "bot_or_deleted_author"

    if (
        normalized_author in _KNOWN_BOT_OR_PLACEHOLDER_AUTHORS
        or _BOT_SUFFIX_RE.search(normalized_author) is not None
    ):
        return True, "bot_or_deleted_author"

    return False, ""


def clean_text(text: Any) -> str:
    """Backward-compatible wrapper delegating to clean_comment_body."""
    return clean_comment_body(text)


def preprocess_text(text: Any) -> str:
    """Backward-compatible wrapper delegating to clean_comment_body."""
    return clean_comment_body(text)


def nlp_preprocess(df: pd.DataFrame, min_length: int = 10) -> pd.DataFrame:
    """Backward-compatible DataFrame preprocessor for legacy callers."""
    if df.empty:
        return df.copy()

    working = df.copy()
    author_series = (
        working["author"] if "author" in working.columns else pd.Series("", index=working.index)
    )
    body_col = "body_raw" if "body_raw" in working.columns else "body"
    body_series = (
        working[body_col] if body_col in working.columns else pd.Series("", index=working.index)
    )

    keep_mask = [
        not is_bot_or_deleted(author, body)[0]
        for author, body in zip(author_series.tolist(), body_series.tolist(), strict=True)
    ]
    working = working.loc[keep_mask].copy()
    cleaned_body = body_series.loc[keep_mask].map(clean_comment_body)
    working[body_col] = cleaned_body
    working = working.loc[cleaned_body.str.len() >= min_length].copy()
    return working
