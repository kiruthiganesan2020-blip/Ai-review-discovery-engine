from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from review_intelligence.models.review import Review


DISCOVERY_QUESTIONS = {
    "discover_new_music": "Why do users struggle to discover new music?",
    "recommendation_frustrations": "What are the most common frustrations with recommendations?",
    "listening_behaviors": "What listening behaviors are users trying to achieve?",
    "repeat_listening": "What causes users to repeatedly listen to the same content?",
    "segment_challenges": "Which user segments experience different discovery challenges?",
    "unmet_needs": "What unmet needs emerge consistently across reviews?",
}

QUESTION_CATEGORIES = {
    "discover_new_music": {"discovery_friction", "playlist_fatigue", "ui_ux_issue"},
    "recommendation_frustrations": {"recommendation_distrust", "playlist_fatigue", "discovery_friction"},
    "listening_behaviors": {"habit_locking", "feature_request", "discovery_friction"},
    "repeat_listening": {"habit_locking", "playlist_fatigue", "recommendation_distrust"},
    "segment_challenges": {"discovery_friction", "recommendation_distrust", "ui_ux_issue"},
    "unmet_needs": {"feature_request", "discovery_friction", "playlist_fatigue"},
}


@dataclass(frozen=True)
class InsightAnswer:
    question: str
    answer: str
    evidence_count: int
    top_categories: list[tuple[str, int]]
    sample_quotes: list[str]


class InsightAnalyzer:
    """Turns tagged feedback into question-level PM insight summaries."""

    def answer_discovery_questions(
        self,
        reviews: list[Review],
        clusters: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, InsightAnswer]:
        return {
            key: self._answer_question(key, question, reviews, clusters or {})
            for key, question in DISCOVERY_QUESTIONS.items()
        }

    def _answer_question(
        self,
        question_key: str,
        question: str,
        reviews: list[Review],
        clusters: dict[int, dict[str, Any]],
    ) -> InsightAnswer:
        target_categories = QUESTION_CATEGORIES[question_key]
        evidence = [
            review
            for review in reviews
            if target_categories.intersection(review.categories) or self._keyword_match(question_key, review.text)
        ]
        category_counts = Counter(cat for review in evidence for cat in review.categories)
        source_counts = Counter(review.source for review in evidence)
        cluster_labels = self._top_cluster_labels(evidence, clusters)
        sample_quotes = [self._quote(review.text) for review in evidence[:3]]

        answer = self._compose_answer(
            question_key,
            evidence_count=len(evidence),
            category_counts=category_counts,
            source_counts=source_counts,
            cluster_labels=cluster_labels,
        )

        return InsightAnswer(
            question=question,
            answer=answer,
            evidence_count=len(evidence),
            top_categories=category_counts.most_common(5),
            sample_quotes=sample_quotes,
        )

    def segment_breakdown(self, reviews: list[Review]) -> dict[str, dict[str, int]]:
        segments: dict[str, Counter[str]] = defaultdict(Counter)
        for review in reviews:
            segment = self._segment_for(review)
            for category in review.categories or ["other"]:
                segments[segment][category] += 1
        return {segment: dict(counts) for segment, counts in segments.items()}

    def _compose_answer(
        self,
        question_key: str,
        evidence_count: int,
        category_counts: Counter[str],
        source_counts: Counter[str],
        cluster_labels: list[str],
    ) -> str:
        if evidence_count == 0:
            return "No tagged evidence yet. Ingest and tag more feedback before drawing a conclusion."

        categories = ", ".join(cat for cat, _ in category_counts.most_common(3)) or "uncategorized feedback"
        sources = ", ".join(source for source, _ in source_counts.most_common(3)) or "available sources"
        themes = "; ".join(cluster_labels[:3])

        stems = {
            "discover_new_music": "Users struggle when discovery surfaces feel repetitive, hard to steer, or buried in the product.",
            "recommendation_frustrations": "The most common recommendation frustrations are mismatch, repetition, and low trust in why something was suggested.",
            "listening_behaviors": "Users are trying to balance effortless lean-back listening with more control over mood, novelty, and familiar favorites.",
            "repeat_listening": "Repeat listening is driven by comfort, weak novelty loops, stale playlists, and recommendations that return users to known tracks.",
            "segment_challenges": "Discovery challenges differ by source and context, with app-store reviewers often surfacing broad usability pain and community channels surfacing deeper workflow needs.",
            "unmet_needs": "Unmet needs cluster around controllable novelty, better explanation, mood or context controls, and ways to escape playlist fatigue.",
        }
        suffix = f" Evidence appears in {evidence_count} items across {sources}, led by {categories}."
        if themes:
            suffix += f" Cluster themes include: {themes}."
        return stems[question_key] + suffix

    def _top_cluster_labels(self, reviews: list[Review], clusters: dict[int, dict[str, Any]]) -> list[str]:
        cluster_counts = Counter(review.cluster_id for review in reviews if review.cluster_id is not None)
        labels = []
        for cluster_id, _ in cluster_counts.most_common(5):
            data = clusters.get(cluster_id) or clusters.get(str(cluster_id))
            if data and data.get("label"):
                labels.append(str(data["label"]))
        return labels

    def _keyword_match(self, question_key: str, text: str) -> bool:
        lowered = text.lower()
        keywords = {
            "discover_new_music": ("discover", "new music", "same songs", "find music"),
            "recommendation_frustrations": ("recommend", "algorithm", "discover weekly", "radio"),
            "listening_behaviors": ("mood", "shuffle", "playlist", "radio", "favorites"),
            "repeat_listening": ("repeat", "same songs", "again", "stale"),
            "segment_challenges": ("student", "family", "podcast", "free", "premium"),
            "unmet_needs": ("wish", "need", "please add", "feature", "would like"),
        }
        return any(keyword in lowered for keyword in keywords[question_key])

    def _segment_for(self, review: Review) -> str:
        text = review.text.lower()
        metadata = {key.lower(): str(value).lower() for key, value in review.metadata.items()}
        joined = " ".join([text, *metadata.values()])
        if "premium" in joined:
            return "premium_users"
        if "free" in joined or "ads" in joined:
            return "free_users"
        if "podcast" in joined:
            return "podcast_listeners"
        if "family" in joined or "kids" in joined:
            return "family_plan_users"
        if review.source in {"reddit", "community_forum"}:
            return "power_users"
        return "general_listeners"

    def _quote(self, text: str) -> str:
        cleaned = text.replace("\n", " ").strip()
        return cleaned[:180] + "..." if len(cleaned) > 180 else cleaned


def build_insight_markdown(answers: dict[str, InsightAnswer], segment_breakdown: dict[str, dict[str, int]]) -> str:
    lines = ["# Discovery Feedback Insight Report", ""]
    for key, result in answers.items():
        lines.append(f"## {result.question}")
        lines.append(result.answer)
        lines.append("")
        lines.append(f"- Evidence count: {result.evidence_count}")
        if result.top_categories:
            cats = ", ".join(f"{cat} ({count})" for cat, count in result.top_categories)
            lines.append(f"- Top categories: {cats}")
        if result.sample_quotes:
            lines.append("- Sample evidence:")
            for quote in result.sample_quotes:
                lines.append(f"  - \"{quote}\"")
        lines.append("")

    lines.append("## Segment Breakdown")
    if not segment_breakdown:
        lines.append("No segment signal available yet.")
    for segment, counts in sorted(segment_breakdown.items()):
        cats = ", ".join(f"{cat} ({count})" for cat, count in sorted(counts.items(), key=lambda item: item[1], reverse=True))
        lines.append(f"- {segment}: {cats}")
    return "\n".join(lines).strip() + "\n"
