from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from review_intelligence.models.review import Review


SUPPORTED_FEEDBACK_SOURCES = {
    "app_store",
    "play_store",
    "reddit",
    "community_forum",
    "social_media",
}

SOURCE_FIELD_PRESETS = {
    "app_store": {"text_field": "review", "source_id_field": "review_id"},
    "play_store": {"text_field": "text", "source_id_field": "source_id"},
    "reddit": {"text_field": "body", "source_id_field": "id"},
    "community_forum": {"text_field": "content", "source_id_field": "post_id"},
    "social_media": {"text_field": "text", "source_id_field": "id"},
}

SUPPORTED_IMPORT_SUFFIXES = {".csv", ".json", ".jsonl"}


class FeedbackImportError(Exception):
    """Raised when a feedback export cannot be imported."""


class FeedbackFileImporter:
    """Imports normalized feedback from CSV, JSON, or JSONL exports."""

    def __init__(
        self,
        source: str,
        text_field: str | None = None,
        source_id_field: str | None = None,
    ) -> None:
        if source not in SUPPORTED_FEEDBACK_SOURCES:
            allowed = ", ".join(sorted(SUPPORTED_FEEDBACK_SOURCES))
            raise FeedbackImportError(f"Unsupported source '{source}'. Expected one of: {allowed}")
        self.source = source
        preset = SOURCE_FIELD_PRESETS[source]
        self.text_field = text_field or preset["text_field"]
        self.source_id_field = source_id_field or preset["source_id_field"]

    def import_file(self, input_path: Path, limit: int | None = None) -> list[Review]:
        records = self._read_records(input_path)
        reviews: list[Review] = []
        seen_ids: set[str] = set()

        for raw in records:
            review = Review.from_feedback_record(
                raw,
                source=self.source,
                source_id_field=self.source_id_field,
                text_field=self.text_field,
            )
            if not review.text or review.id in seen_ids:
                continue
            seen_ids.add(review.id)
            reviews.append(review)
            if limit is not None and len(reviews) >= limit:
                break

        return reviews

    def _read_records(self, input_path: Path) -> list[dict[str, Any]]:
        suffix = input_path.suffix.lower()
        if suffix == ".csv":
            with input_path.open(encoding="utf-8", newline="") as f:
                return [dict(row) for row in csv.DictReader(f)]

        if suffix == ".jsonl":
            records = []
            with input_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        if isinstance(record, dict):
                            records.append(record)
            return records

        if suffix == ".json":
            with input_path.open(encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, list):
                return [item for item in payload if isinstance(item, dict)]
            if isinstance(payload, dict):
                for key in ("reviews", "items", "data", "posts", "comments"):
                    value = payload.get(key)
                    if isinstance(value, list):
                        return [item for item in value if isinstance(item, dict)]
            raise FeedbackImportError(f"Could not find a list of records in {input_path}")

        raise FeedbackImportError(f"Unsupported file type: {input_path.suffix}")


def infer_source_from_path(input_path: Path) -> str:
    """Infer a supported source from a file name such as reddit_export.jsonl."""
    normalized = input_path.stem.lower().replace("-", "_")
    for source in sorted(SUPPORTED_FEEDBACK_SOURCES, key=len, reverse=True):
        if source in normalized:
            return source
    raise FeedbackImportError(
        f"Could not infer source from {input_path.name}. Include one of: "
        f"{', '.join(sorted(SUPPORTED_FEEDBACK_SOURCES))}"
    )


def iter_import_files(input_dir: Path) -> list[Path]:
    """Return importable files in deterministic order."""
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMPORT_SUFFIXES
    )
