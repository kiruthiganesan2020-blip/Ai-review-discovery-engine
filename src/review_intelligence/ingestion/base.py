from __future__ import annotations

from abc import ABC, abstractmethod

from review_intelligence.models.review import Review


class BaseScraper(ABC):
    @abstractmethod
    def fetch_reviews(self, app_id: str, limit: int = 500) -> list[Review]:
        """Fetch reviews for the given app and return normalized Review objects."""

    @abstractmethod
    def source_name(self) -> str:
        """Return the source identifier (e.g. play_store)."""
