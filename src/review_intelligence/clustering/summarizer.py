from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)


class ClusterSummarizer:
    """Generates LLM-based summaries for review clusters."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", top_n: int = 10):
        """
        Args:
            api_key: OpenAI API key.
            model: Model to use for summarization.
            top_n: Number of top reviews to sample per cluster for summary.
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.top_n = top_n

    def summarize_clusters(
        self,
        clusters: dict[int, list[str]],
        cluster_labels: list[int] | None = None,
    ) -> dict[int, dict[str, Any]]:
        """
        Generate summaries for each cluster.

        Args:
            clusters: Dictionary mapping cluster_id to list of review texts.
            cluster_labels: Optional list of cluster labels for all reviews (for noise handling).

        Returns:
            Dictionary mapping cluster_id to summary dict with label and description.
        """
        summaries = {}

        for cluster_id, reviews in clusters.items():
            if cluster_id == -1:
                # Skip noise cluster
                summaries[cluster_id] = {
                    "label": "Noise/Outliers",
                    "description": "Reviews that don't fit into any clear theme",
                    "size": len(reviews),
                }
                continue

            if not reviews:
                continue

            logger.info(f"Summarizing cluster {cluster_id} ({len(reviews)} reviews)")

            # Sample top N reviews
            sample_reviews = reviews[: self.top_n]
            summary = self._summarize_single_cluster(sample_reviews)
            summary["size"] = len(reviews)
            summaries[cluster_id] = summary

        return summaries

    def _summarize_single_cluster(self, reviews: list[str]) -> dict[str, Any]:
        """Generate a summary for a single cluster."""
        reviews_text = "\n".join(f"- {review}" for review in reviews)

        prompt = f"""Analyze the following Spotify user reviews and provide:
1. A short, descriptive label (3-6 words) for the main theme
2. A 1-2 sentence summary of what these reviews have in common

Reviews:
{reviews_text}

Return your response as JSON with keys "label" and "description"."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a product analyst analyzing user feedback for Spotify.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content
            parsed = json.loads(content)

            return {
                "label": parsed.get("label", "Unknown Theme"),
                "description": parsed.get("description", "No description available"),
            }

        except Exception as e:
            logger.error(f"Failed to summarize cluster: {e}")
            return {
                "label": "Unknown Theme",
                "description": "Failed to generate summary",
            }
