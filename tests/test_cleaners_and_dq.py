from datetime import UTC, date, datetime

import pandas as pd
import pytest

from src.quality import (
    DataQualityError,
    validate_gold_country_daily,
    validate_silver_clean,
    validate_silver_scored,
)
from src.utils.cleaners import clean_comment_body, is_bot_or_deleted, nlp_preprocess

FIXED_TS = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)


def test_clean_comment_body_preserves_multilingual_emojis_punctuation_and_casing():
    raw = (
        "Türkiye'de 2026'da HARİKA! 😂🔥🇹🇷 👨‍👩‍👧‍👦 "
        "Şuna bak: [habere bak](https://example.com/a?x=1) "
        "ve www.reddit.com/r/turkey &amp; &quot;merhaba&quot;\n\t\x00\u200b   !!!"
    )
    cleaned = clean_comment_body(raw)

    assert "Türkiye'de 2026'da HARİKA!" in cleaned
    assert "😂🔥🇹🇷" in cleaned
    assert "👨‍👩‍👧‍👦" in cleaned
    assert "habere bak" in cleaned
    assert "https://" not in cleaned
    assert "www.reddit.com" not in cleaned
    assert '& "merhaba"' in cleaned
    assert "\x00" not in cleaned
    assert "\u200b" not in cleaned
    assert "  " not in cleaned
    assert cleaned.endswith("!!!")


def test_clean_comment_body_handles_none_and_non_latin():
    assert clean_comment_body(None) == ""
    assert clean_comment_body(float("nan")) == ""
    assert clean_comment_body("Привет мир! Γεια σου κόσμε!") == "Привет мир! Γεια σου κόσμε!"


@pytest.mark.parametrize(
    ("author", "body", "expected"),
    [
        ("AutoModerator", "I am a bot comment.", (True, "bot_or_deleted_author")),
        ("RemindMeBot", "Reminder set for 1 day.", (True, "bot_or_deleted_author")),
        ("my_helper_bot", "Automated reply here.", (True, "bot_or_deleted_author")),
        ("news-bot", "Summary of the post.", (True, "bot_or_deleted_author")),
        ("[deleted]", "Valid comment text here.", (True, "bot_or_deleted_author")),
        ("alice", "[deleted]", (True, "deleted_or_removed_body")),
        ("alice", "[removed]", (True, "deleted_or_removed_body")),
        ("alice", "   ", (True, "empty_body")),
        ("alice", None, (True, "empty_body")),
        ("robot", "Human talking about robotics today!", (False, "")),
        ("talbot", "Great weather in Berlin this week.", (False, "")),
        ("abbott", "Really nice coffee shop nearby.", (False, "")),
    ],
)
def test_is_bot_or_deleted(author, body, expected):
    assert is_bot_or_deleted(author, body) == expected


def test_validate_silver_clean_splits_valid_and_quarantine():
    df = pd.DataFrame(
        [
            {
                "comment_id": "c1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user1",
                "body_raw": "Harika bir gün! 😊 https://example.com",
                "score": 15,
                "is_submitter": True,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": "c1",
                "post_id": "p1",
                "parent_id": "t3_p1",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user1",
                "body_raw": "Duplicate comment id should be quarantined.",
                "score": 2,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": None,
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user2",
                "body_raw": "Missing comment id row.",
                "score": 1,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": "c_bot",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "AutoModerator",
                "body_raw": "Please follow subreddit rules.",
                "score": 1,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": "c_del",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user3",
                "body_raw": "[removed]",
                "score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": "c_empty",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user4",
                "body_raw": "   ",
                "score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
            {
                "comment_id": "c_short",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "user5",
                "body_raw": "ok",
                "score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
            },
        ]
    )

    valid_df, quarantine_df = validate_silver_clean(df, min_comment_length=10, run_ts=FIXED_TS)

    assert valid_df["comment_id"].tolist() == ["c1"]
    assert valid_df.loc[0, "body_clean"] == "Harika bir gün! 😊"
    assert valid_df.loc[0, "comment_score"] == 15
    assert valid_df.loc[0, "comment_date"] == date(2026, 12, 26)
    assert valid_df.loc[0, "cleaned_at_utc"] == pd.Timestamp(FIXED_TS)

    reasons = set(quarantine_df["reason"].tolist())
    assert reasons == {
        "duplicate_comment_id",
        "missing_required_field",
        "bot_or_deleted_author",
        "deleted_or_removed_body",
        "empty_body",
        "too_short",
    }
    assert (quarantine_df["stage"] == "silver_clean").all()


def test_validate_silver_scored_accepts_3_and_5_class_and_quarantines_invalid():
    df = pd.DataFrame(
        [
            {
                "comment_id": "s1",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "u1",
                "body_raw": "Çok güzel!",
                "body_clean": "Çok güzel!",
                "comment_score": 5,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "POSITIVE",
                "sentiment_score": 0.92,
                "polarity": 1.0,
                "weighted_sentiment": 0.92,
                "model_name": "roberta",
            },
            {
                "comment_id": "s2",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "germany",
                "country": "Germany",
                "author": "u2",
                "body_raw": "Not great, could be better.",
                "body_clean": "Not great, could be better.",
                "comment_score": 2,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "negative",
                "sentiment_score": 0.80,
                "polarity": -0.5,
                "weighted_sentiment": -0.40,
                "model_name": "distilbert",
            },
            {
                "comment_id": "s_err",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "germany",
                "country": "Germany",
                "author": "u3",
                "body_raw": "Broken inference row.",
                "body_clean": "Broken inference row.",
                "comment_score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "ERROR",
                "sentiment_score": 0.0,
                "polarity": 0.0,
                "weighted_sentiment": 0.0,
                "model_name": "roberta",
            },
            {
                "comment_id": "s_score",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "germany",
                "country": "Germany",
                "author": "u4",
                "body_raw": "Out of range score.",
                "body_clean": "Out of range score.",
                "comment_score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "POSITIVE",
                "sentiment_score": 1.5,
                "polarity": 1.0,
                "weighted_sentiment": 1.0,
                "model_name": "roberta",
            },
            {
                "comment_id": "s_weight",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "germany",
                "country": "Germany",
                "author": "u5",
                "body_raw": "Out of range weighted sentiment.",
                "body_clean": "Out of range weighted sentiment.",
                "comment_score": 0,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "NEGATIVE",
                "sentiment_score": 0.9,
                "polarity": -1.0,
                "weighted_sentiment": -1.4,
                "model_name": "roberta",
            },
            {
                "comment_id": "s1",
                "post_id": "p1",
                "parent_id": "",
                "subreddit": "turkey",
                "country": "Turkey",
                "author": "u1",
                "body_raw": "Duplicate scored id.",
                "body_clean": "Duplicate scored id.",
                "comment_score": 5,
                "is_submitter": False,
                "created_utc": FIXED_TS,
                "sentiment_label": "POSITIVE",
                "sentiment_score": 0.9,
                "polarity": 1.0,
                "weighted_sentiment": 0.9,
                "model_name": "roberta",
            },
        ]
    )

    valid_df, quarantine_df = validate_silver_scored(df, run_ts=FIXED_TS)

    assert valid_df["comment_id"].tolist() == ["s1", "s2"]
    assert valid_df["sentiment_label"].tolist() == ["POSITIVE", "NEGATIVE"]
    assert valid_df["polarity"].tolist() == [1.0, -0.5]
    assert set(quarantine_df["reason"].tolist()) == {
        "invalid_sentiment_label",
        "invalid_sentiment_score",
        "invalid_polarity_or_weight",
        "duplicate_comment_id",
    }


def test_validate_gold_country_daily():
    good = pd.DataFrame(
        [
            {
                "country": "Turkey",
                "comment_date": date(2026, 12, 26),
                "comment_count": 20,
                "happiness_value": 0.15,
                "positive_ratio": 0.50,
                "neutral_ratio": 0.25,
                "negative_ratio": 0.25,
            }
        ]
    )
    validate_gold_country_daily(good)

    with pytest.raises(DataQualityError):
        validate_gold_country_daily(pd.concat([good, good], ignore_index=True))

    bad_count = good.assign(comment_count=0)
    with pytest.raises(DataQualityError):
        validate_gold_country_daily(bad_count)

    bad_happiness = good.assign(happiness_value=1.2)
    with pytest.raises(DataQualityError):
        validate_gold_country_daily(bad_happiness)

    bad_ratio = good.assign(positive_ratio=0.9)
    with pytest.raises(DataQualityError):
        validate_gold_country_daily(bad_ratio)


def test_nlp_preprocess_legacy_wrapper_preserves_original_df():
    df = pd.DataFrame(
        {
            "author": ["AutoModerator", "user1"],
            "body": ["Bot message here.", "Harika haber! 😊 https://example.com"],
        }
    )
    out = nlp_preprocess(df, min_length=10)
    assert len(out) == 1
    assert out.iloc[0]["body"] == "Harika haber! 😊"
    assert "https://example.com" in df.iloc[1]["body"]
