from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from review_intelligence.config.settings import PlayStoreConfig, load_settings
from review_intelligence.ingestion.play_store import (
    GooglePlayStoreScraper,
    OutscraperPlayStoreScraper,
    ScraperError,
    create_play_store_scraper,
)
from review_intelligence.models.review import Review
from review_intelligence.pipeline.runner import save_reviews


def test_review_from_outscraper_play_store() -> None:
    raw = {
        "author_title": "Test User",
        "author_id": "123456789",
        "review_text": "Discover Weekly always repeats the same artists.",
        "review_rating": 2,
        "review_likes": 5,
        "version": "8.9.0",
        "review_timestamp": 1700000000,
        "review_datetime_utc": "11/14/2023 22:13:20",
    }
    review = Review.from_outscraper_play_store(raw)

    assert review.source == "play_store"
    assert review.text == "Discover Weekly always repeats the same artists."
    assert review.rating == 2.0
    assert review.author == "Test User"
    assert review.created_at == datetime.fromtimestamp(1700000000, tz=timezone.utc)
    assert review.metadata["review_likes"] == 5


def test_review_from_google_play_scraper() -> None:
    raw = {
        "reviewId": "abc-123",
        "userName": "Jane",
        "content": "Same songs every week on Discover Weekly.",
        "score": 3,
        "at": datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        "thumbsUpCount": 12,
        "appVersion": "8.9.10",
        "replyContent": None,
    }
    review = Review.from_google_play_scraper(raw)

    assert review.source_id == "abc-123"
    assert review.author == "Jane"
    assert review.rating == 3.0
    assert review.metadata["review_likes"] == 12


def test_outscraper_parse_results() -> None:
    scraper = OutscraperPlayStoreScraper(
        PlayStoreConfig(max_retries=1),
        api_key="test-key",
    )
    raw = [[
        {"author_id": "1", "review_text": "Great app", "review_rating": 5, "review_timestamp": 1700000000},
        {"author_id": "1", "review_text": "Duplicate", "review_rating": 5, "review_timestamp": 1700000001},
        {"author_id": "2", "review_text": "", "review_rating": 1},
    ]]
    reviews = scraper._parse_results(raw)
    assert len(reviews) == 1


@patch("review_intelligence.ingestion.play_store.OutscraperClient")
def test_outscraper_fetch_reviews(mock_client_cls: MagicMock) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.google_play_reviews.return_value = [[
        {
            "author_id": "99",
            "author_title": "Alex",
            "review_text": "Recommendations feel stale.",
            "review_rating": 2,
            "review_timestamp": 1700000000,
        }
    ]]

    scraper = OutscraperPlayStoreScraper(PlayStoreConfig(), api_key="test-key")
    reviews = scraper.fetch_reviews("com.spotify.music", limit=1)

    mock_client.google_play_reviews.assert_called_once_with(
        "com.spotify.music",
        reviews_limit=1,
        sort="newest",
        language="en",
        async_request=False,
    )
    assert len(reviews) == 1
    assert reviews[0].text == "Recommendations feel stale."


def test_google_play_scraper_fetch_reviews() -> None:
    scraper = GooglePlayStoreScraper(PlayStoreConfig(provider="google_play_scraper"))
    batch = [
        {
            "reviewId": "r1",
            "userName": "Sam",
            "content": "Hard to discover new music.",
            "score": 2,
            "at": datetime(2024, 2, 1, tzinfo=timezone.utc),
            "thumbsUpCount": 0,
            "appVersion": "1.0",
        }
    ]

    with patch.object(scraper, "_fetch_batch", return_value=(batch, None)):
        with patch("review_intelligence.ingestion.play_store.time.sleep"):
            reviews = scraper.fetch_reviews("com.spotify.music", limit=1)

    assert len(reviews) == 1
    assert reviews[0].author == "Sam"


def test_create_play_store_scraper_unknown_provider() -> None:
    with pytest.raises(ScraperError):
        create_play_store_scraper(PlayStoreConfig(provider="invalid"))


def test_save_reviews(tmp_path: Path) -> None:
    review = Review(
        id="abc",
        source="play_store",
        source_id="1",
        text="Test review",
        rating=4.0,
    )
    output = save_reviews([review], tmp_path, "play_store")
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert "Test review" in content


def test_load_settings() -> None:
    settings = load_settings()
    assert settings.ingestion.app_id == "com.spotify.music"
    assert settings.paths.raw_dir == "data/raw"
