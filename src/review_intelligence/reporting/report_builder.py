from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from review_intelligence.models.review import Review

logger = logging.getLogger(__name__)


class ReportBuilder:
    """Builds PM-facing markdown reports from clustered review data."""

    def build_report(
        self,
        reviews: list[Review],
        clusters: dict[int, dict[str, Any]],
        category_stats: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """
        Build a comprehensive markdown report.

        Args:
            reviews: List of all reviews.
            clusters: Cluster definitions with labels and summaries.
            category_stats: Category distribution statistics.
            output_path: Path to save the markdown report.

        Returns:
            Path to the generated report.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Calculate summary statistics
        total_reviews = len(reviews)
        num_clusters = len([c for c in clusters.keys() if c != -1])
        noise_count = len(clusters.get(-1, {}).get("reviews", [])) if -1 in clusters else 0

        # Get date range
        dates = [r.created_at for r in reviews if r.created_at]
        date_range = ""
        if dates:
            min_date = min(dates).strftime("%Y-%m-%d")
            max_date = max(dates).strftime("%Y-%m-%d")
            date_range = f"{min_date} to {max_date}"

        # Build report sections
        sections = []

        # Header
        sections.append(self._build_header(total_reviews, date_range))

        # Summary
        sections.append(self._build_summary(total_reviews, num_clusters, noise_count, category_stats))

        # Category breakdown
        sections.append(self._build_category_breakdown(category_stats, reviews))

        # Top clusters
        sections.append(self._build_top_clusters(clusters, reviews))

        # Recommendations
        sections.append(self._build_recommendations(clusters, category_stats))

        # Combine sections
        report = "\n\n".join(sections)

        with output_path.open("w", encoding="utf-8") as f:
            f.write(report)

        logger.info("Generated report: %s", output_path)
        return output_path

    def _build_header(self, total_reviews: int, date_range: str) -> str:
        """Build report header."""
        date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        return f"""# Spotify Review Intelligence Report

**Generated:** {date_str}
**Total Reviews Analyzed:** {total_reviews}
**Date Range:** {date_range}
"""

    def _build_summary(
        self,
        total_reviews: int,
        num_clusters: int,
        noise_count: int,
        category_stats: dict[str, Any],
    ) -> str:
        """Build executive summary."""
        cat_dist = category_stats.get("category_distribution", {})
        top_category = max(cat_dist.items(), key=lambda x: x[1])[0] if cat_dist else "N/A"
        top_category_pct = (cat_dist[top_category] / total_reviews * 100) if total_reviews > 0 else 0

        return f"""## Executive Summary

- **Total reviews analyzed:** {total_reviews}
- **Themes identified:** {num_clusters}
- **Uncategorized (noise):** {noise_count} ({noise_count / total_reviews * 100:.1f}%)
- **Top category:** {top_category} ({top_category_pct:.1f}%)
"""

    def _build_category_breakdown(
        self, category_stats: dict[str, Any], reviews: list[Review]
    ) -> str:
        """Build category breakdown section."""
        cat_dist = category_stats.get("category_distribution", {})
        sent_dist = category_stats.get("sentiment_distribution", {})

        lines = ["## Category Breakdown\n"]
        lines.append("| Category | Count | % | Sample Quote |")
        lines.append("|----------|-------|---|--------------|")

        # Get sample quotes for each category
        for cat, count in sorted(cat_dist.items(), key=lambda x: x[1], reverse=True):
            pct = count / len(reviews) * 100 if reviews else 0
            sample = self._get_sample_quote(reviews, cat)
            lines.append(f"| {cat} | {count} | {pct:.1f}% | {sample} |")

        lines.append("\n### Sentiment Distribution\n")
        for sent, count in sorted(sent_dist.items(), key=lambda x: x[1], reverse=True):
            pct = count / len(reviews) * 100 if reviews else 0
            lines.append(f"- **{sent}:** {count} ({pct:.1f}%)")

        return "\n".join(lines)

    def _build_top_clusters(
        self, clusters: dict[int, dict[str, Any]], reviews: list[Review]
    ) -> str:
        """Build top clusters section."""
        lines = ["## Top Themes\n"]

        # Sort clusters by size (excluding noise)
        sorted_clusters = sorted(
            [(cid, data) for cid, data in clusters.items() if cid != -1],
            key=lambda x: x[1].get("size", 0),
            reverse=True,
        )

        for cluster_id, cluster_data in sorted_clusters[:10]:  # Top 10 clusters
            label = cluster_data.get("label", "Unknown")
            description = cluster_data.get("description", "")
            size = cluster_data.get("size", 0)

            lines.append(f"### {label} (n={size})")
            lines.append(f"{description}\n")

            # Get sample reviews for this cluster
            sample_reviews = self._get_cluster_sample_reviews(reviews, cluster_id, 3)
            if sample_reviews:
                lines.append("**Sample reviews:**")
                for i, review in enumerate(sample_reviews, 1):
                    lines.append(f"{i}. \"{review.text[:150]}...\"")
                lines.append("")

        return "\n".join(lines)

    def _build_recommendations(
        self, clusters: dict[int, dict[str, Any]], category_stats: dict[str, Any]
    ) -> str:
        """Build recommendations section."""
        lines = ["## Recommendations\n"]

        cat_dist = category_stats.get("category_distribution", {})

        # Generate recommendations based on top categories
        recommendations = []

        if "discovery_friction" in cat_dist and cat_dist["discovery_friction"] > len(cat_dist) * 0.2:
            recommendations.append(
                "- **Discovery friction** is a top concern. Consider improving recommendation diversity and reducing repetition in Discover Weekly."
            )

        if "ui_ux_issue" in cat_dist and cat_dist["ui_ux_issue"] > len(cat_dist) * 0.15:
            recommendations.append(
                "- **UI/UX issues** are prevalent. Prioritize usability testing and interface improvements."
            )

        if "feature_request" in cat_dist and cat_dist["feature_request"] > len(cat_dist) * 0.1:
            recommendations.append(
                "- **Feature requests** indicate strong user demand. Review and prioritize the most requested features."
            )

        if recommendations:
            lines.extend(recommendations)
        else:
            lines.append("Review cluster themes above for specific actionable insights.")

        return "\n".join(lines)

    def _get_sample_quote(self, reviews: list[Review], category: str) -> str:
        """Get a sample quote for a category."""
        for review in reviews:
            if category in review.categories:
                quote = review.text.replace("\n", " ").strip()
                return quote[:80] + "..." if len(quote) > 80 else quote
        return "N/A"

    def _get_cluster_sample_reviews(
        self, reviews: list[Review], cluster_id: int, max_samples: int
    ) -> list[Review]:
        """Get sample reviews for a cluster."""
        cluster_reviews = [r for r in reviews if r.cluster_id == cluster_id]
        return cluster_reviews[:max_samples]
