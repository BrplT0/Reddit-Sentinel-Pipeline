import csv
from pathlib import Path

from src.core.settings import VALID_CATEGORIES

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "assets" / "subreddits.csv.template"


def test_subreddits_template_has_full_global_catalog():
    with TEMPLATE_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) >= 180

    categories = {row["category"] for row in rows}
    expected_categories = VALID_CATEGORIES - {"all"}
    assert expected_categories.issubset(categories)

    europe_rows = [row for row in rows if row["category"] == "europe"]
    assert len(europe_rows) >= 40

    europe_map = {row["subreddit"]: row["country"] for row in europe_rows}
    assert europe_map["france"] == "France"
    assert europe_map["germany"] == "Germany"
    assert europe_map["turkey"] == "Turkey"
    assert europe_map["suomi"] == "Finland"
    assert europe_map["unitedkingdom"] == "United Kingdom"
    assert europe_map["AskARussian"] == "Russia"

    all_map = {row["subreddit"]: row["country"] for row in rows}
    assert all_map["AskAnAmerican"] == "United States"
    assert all_map["brasil"] == "Brazil"
    assert all_map["vzla"] == "Venezuela"

    seen: set[tuple[str, str]] = set()
    for row in rows:
        sub = row["subreddit"].strip()
        country = row["country"].strip()
        cat = row["category"].strip()
        assert sub
        assert country
        key = (sub, cat)
        assert key not in seen, f"Duplicate entry: {key}"
        seen.add(key)
