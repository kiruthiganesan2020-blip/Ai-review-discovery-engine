from __future__ import annotations

import logging
import os
import time
from typing import Any

from outscraper import OutscraperClient

from review_intelligence.config.settings import PlayStoreConfig
from review_intelligence.ingestion.base import BaseScraper
from review_intelligence.models.review import Review

logger = logging.getLogger(__name__)

SORT_MAP = {
    "newest": "newest",
    "most_relevant": "most_relevant",
    "rating": "rating",
    "NEWEST": "newest",
    "MOST_RELEVANT": "most_relevant",
    "RATING": "rating",
}


class ScraperError(Exception):
    """Raised when review ingestion fails after retries."""


class OutscraperPlayStoreScraper(BaseScraper):
    """Fetch Google Play reviews via the Outscraper API."""

    def __init__(self, config: PlayStoreConfig, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("OUTSCRAPER_API_KEY", "")
        if not key:
            raise ScraperError("OUTSCRAPER_API_KEY is required when provider=outscraper")

        self.config = config
        self.sort = SORT_MAP.get(config.sort, config.sort.lower())
        self._client = OutscraperClient(api_key=key)

    def source_name(self) -> str:
        return "play_store"

    def fetch_reviews(self, app_id: str, limit: int = 500) -> list[Review]:
        logger.info(
            "Fetching Play Store reviews via Outscraper for %s (limit=%d, sort=%s)",
            app_id,
            limit,
            self.sort,
        )
        start = time.perf_counter()
        raw_batches = self._call_with_retry(app_id, limit)
        reviews = self._parse_results(raw_batches)
        elapsed = time.perf_counter() - start
        logger.info("Fetched %d reviews in %.1fs", len(reviews), elapsed)
        return reviews

    def _call_with_retry(self, app_id: str, limit: int) -> list[Any]:
        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                return self._client.google_play_reviews(
                    app_id,
                    reviews_limit=limit,
                    sort=self.sort,
                    language=self.config.lang,
                    async_request=self.config.async_mode,
                )
            except Exception as exc:
                last_error = exc
                if attempt == self.config.max_retries:
                    break
                wait = 2**attempt
                logger.warning(
                    "Outscraper request failed (attempt %d/%d): %s. Retrying in %ds",
                    attempt,
                    self.config.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise ScraperError(
            f"Outscraper failed after {self.config.max_retries} attempts"
        ) from last_error

    def _parse_results(self, raw_batches: list[Any]) -> list[Review]:
        reviews: list[Review] = []
        seen_ids: set[str] = set()

        batches = raw_batches if raw_batches else []
        if batches and not isinstance(batches[0], list):
            batches = [batches]

        for batch in batches:
            if not isinstance(batch, list):
                batch = [batch]
            for item in batch:
                if not isinstance(item, dict):
                    continue
                text = (item.get("review_text") or "").strip()
                if not text:
                    continue
                review = Review.from_outscraper_play_store(item)
                if review.id in seen_ids:
                    continue
                seen_ids.add(review.id)
                reviews.append(review)

        return reviews


class GooglePlayStoreScraper(BaseScraper):
    """Fetch Google Play reviews via the google-play-scraper library."""

    BATCH_SIZE = 200

    def __init__(self, config: PlayStoreConfig) -> None:
        self.config = config
        self._sort = self._resolve_sort(config.sort)

    def source_name(self) -> str:
        return "play_store"

    def fetch_reviews(self, app_id: str, limit: int = 500) -> list[Review]:
        from google_play_scraper import reviews

        logger.info(
            "Fetching Play Store reviews via google-play-scraper for %s (limit=%d, sort=%s)",
            app_id,
            limit,
            self.config.sort,
        )
        start = time.perf_counter()
        collected: list[Review] = []
        seen_ids: set[str] = set()
        continuation_token = None

        while len(collected) < limit:
            batch_size = min(self.BATCH_SIZE, limit - len(collected))
            batch, continuation_token = self._fetch_batch(
                reviews,
                app_id,
                batch_size,
                continuation_token,
            )
            if not batch:
                break

            for item in batch:
                text = (item.get("content") or "").strip()
                if not text:
                    continue
                review = Review.from_google_play_scraper(item)
                if review.id in seen_ids:
                    continue
                seen_ids.add(review.id)
                collected.append(review)
                if len(collected) >= limit:
                    break

            if not continuation_token:
                break

            time.sleep(self.config.request_delay_seconds)

        elapsed = time.perf_counter() - start
        logger.info("Fetched %d reviews in %.1fs", len(collected), elapsed)
        return collected

    def _fetch_batch(
        self,
        reviews_fn: Any,
        app_id: str,
        count: int,
        continuation_token: Any,
    ) -> tuple[list[dict[str, Any]], Any]:
        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "app_id": app_id,
                    "lang": self.config.lang,
                    "country": self.config.country,
                    "sort": self._sort,
                    "count": count,
                }
                if continuation_token:
                    kwargs["continuation_token"] = continuation_token
                return reviews_fn(**kwargs)
            except Exception as exc:
                last_error = exc
                if attempt == self.config.max_retries:
                    break
                wait = 2**attempt
                logger.warning(
                    "google-play-scraper request failed (attempt %d/%d): %s. Retrying in %ds",
                    attempt,
                    self.config.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise ScraperError(
            f"google-play-scraper failed after {self.config.max_retries} attempts"
        ) from last_error

    @staticmethod
    def _resolve_sort(sort: str) -> Any:
        from google_play_scraper import Sort

        mapping = {
            "newest": Sort.NEWEST,
            "NEWEST": Sort.NEWEST,
            "most_relevant": Sort.MOST_RELEVANT,
            "MOST_RELEVANT": Sort.MOST_RELEVANT,
            "rating": Sort.RATING,
            "RATING": Sort.RATING,
        }
        return mapping.get(sort, Sort.NEWEST)


def create_play_store_scraper(config: PlayStoreConfig, api_key: str | None = None) -> BaseScraper:
    provider = config.provider.lower()
    if provider == "outscraper":
        return OutscraperPlayStoreScraper(config, api_key=api_key)
    if provider == "google_play_scraper":
        return GooglePlayStoreScraper(config)
    raise ScraperError(f"Unknown play_store provider: {config.provider}")
