from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class Review(BaseModel):
    id: str
    source: str
    source_id: str
    text: str
    rating: float | None = None
    author: str | None = None
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Phase 3 enrichment fields
    categories: list[str] = Field(default_factory=list)
    sentiment: str | None = None
    confidence: float | None = None

    # Phase 2 Gemini processing fields
    theme: str | None = None
    feature_mentioned: str | None = None
    user_segment_signal: str | None = None
    discovery_pain_point: str | None = None
    representative_quote: str | None = None
    reasoning: str | None = None

    # Phase 4 clustering fields
    embedding: list[float] | None = None
    cluster_id: int | None = None

    @staticmethod
    def make_id(source: str, source_id: str) -> str:
        payload = f"{source}:{source_id}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @classmethod
    def from_outscraper_play_store(cls, raw: dict[str, Any]) -> Review:
        source_id = str(
            raw.get("review_id")
            or raw.get("author_id")
            or hashlib.sha256((raw.get("review_text") or "").encode()).hexdigest()[:16]
        )
        timestamp = raw.get("review_timestamp")
        created_at = None
        if timestamp:
            created_at = datetime.fromtimestamp(int(timestamp), tz=timezone.utc)

        return cls(
            id=cls.make_id("play_store", source_id),
            source="play_store",
            source_id=source_id,
            text=(raw.get("review_text") or "").strip(),
            rating=float(raw["review_rating"]) if raw.get("review_rating") is not None else None,
            author=raw.get("author_title"),
            created_at=created_at,
            metadata={
                "review_likes": raw.get("review_likes"),
                "app_version": raw.get("version"),
                "owner_answer": raw.get("owner_answer"),
                "review_datetime_utc": raw.get("review_datetime_utc"),
            },
        )

    @classmethod
    def from_google_play_scraper(cls, raw: dict[str, Any]) -> Review:
        source_id = str(raw.get("reviewId") or hashlib.sha256((raw.get("content") or "").encode()).hexdigest()[:16])
        created_at = raw.get("at")
        if created_at and created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)

        return cls(
            id=cls.make_id("play_store", source_id),
            source="play_store",
            source_id=source_id,
            text=(raw.get("content") or "").strip(),
            rating=float(raw["score"]) if raw.get("score") is not None else None,
            author=raw.get("userName"),
            created_at=created_at,
            metadata={
                "review_likes": raw.get("thumbsUpCount"),
                "app_version": raw.get("appVersion"),
                "owner_answer": raw.get("replyContent"),
            },
        )

    @classmethod
    def from_feedback_record(
        cls,
        raw: dict[str, Any],
        source: str,
        source_id_field: str = "source_id",
        text_field: str = "text",
    ) -> Review:
        """Normalize a row exported from App Store, Reddit, forums, or social tools."""
        text = str(raw.get(text_field) or raw.get("body") or raw.get("content") or "").strip()
        source_id = str(
            raw.get(source_id_field)
            or raw.get("id")
            or hashlib.sha256(f"{source}:{text}".encode()).hexdigest()[:16]
        )
        created_at = cls._parse_datetime(raw.get("created_at") or raw.get("date") or raw.get("timestamp"))
        rating = raw.get("rating") or raw.get("score") or raw.get("stars")

        metadata = {
            key: value
            for key, value in raw.items()
            if key
            not in {
                source_id_field,
                text_field,
                "id",
                "body",
                "content",
                "review",
                "rating",
                "score",
                "stars",
                "author",
                "user",
                "username",
                "created_at",
                "date",
                "timestamp",
            }
        }

        return cls(
            id=cls.make_id(source, source_id),
            source=source,
            source_id=source_id,
            text=text,
            rating=float(rating) if rating not in (None, "") else None,
            author=raw.get("author") or raw.get("user") or raw.get("username"),
            created_at=created_at,
            metadata=metadata,
        )

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        if value in (None, ""):
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)

        text = str(value).strip()
        if text.isdigit():
            return datetime.fromtimestamp(int(text), tz=timezone.utc)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
