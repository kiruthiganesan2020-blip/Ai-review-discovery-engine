from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from review_intelligence.models.review import Review

logger = logging.getLogger(__name__)


class DataExporter:
    """Exports review data to CSV and JSON formats."""

    def export_csv(self, reviews: list[Review], output_path: Path) -> Path:
        """
        Export reviews to CSV format.

        Args:
            reviews: List of Review objects to export.
            output_path: Path to save the CSV file.

        Returns:
            Path to the exported CSV file.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Flatten review data for CSV
        fieldnames = [
            "id",
            "source",
            "source_id",
            "text",
            "rating",
            "author",
            "created_at",
            "categories",
            "sentiment",
            "confidence",
            "cluster_id",
        ]

        with output_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for review in reviews:
                row = {
                    "id": review.id,
                    "source": review.source,
                    "source_id": review.source_id,
                    "text": review.text,
                    "rating": review.rating,
                    "author": review.author,
                    "created_at": review.created_at.isoformat() if review.created_at else None,
                    "categories": ", ".join(review.categories),
                    "sentiment": review.sentiment,
                    "confidence": review.confidence,
                    "cluster_id": review.cluster_id,
                }
                writer.writerow(row)

        logger.info("Exported %d reviews to CSV: %s", len(reviews), output_path)
        return output_path

    def export_json(self, reviews: list[Review], output_path: Path) -> Path:
        """
        Export reviews to JSON format.

        Args:
            reviews: List of Review objects to export.
            output_path: Path to save the JSON file.

        Returns:
            Path to the exported JSON file.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = [review.model_dump() for review in reviews]

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info("Exported %d reviews to JSON: %s", len(reviews), output_path)
        return output_path

    def export_clusters_json(
        self, clusters: dict[int, dict[str, Any]], output_path: Path
    ) -> Path:
        """
        Export cluster definitions to JSON.

        Args:
            clusters: Dictionary of cluster definitions.
            output_path: Path to save the JSON file.

        Returns:
            Path to the exported JSON file.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(clusters, f, indent=2, ensure_ascii=False)

        logger.info("Exported %d clusters to JSON: %s", len(clusters), output_path)
        return output_path
