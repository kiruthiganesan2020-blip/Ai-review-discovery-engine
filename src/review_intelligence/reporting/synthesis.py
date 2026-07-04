from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from review_intelligence.models.review import Review
from review_intelligence.reporting.insights import InsightAnalyzer


@dataclass(frozen=True)
class ThemeSummary:
    theme: str
    count: int
    sentiment: dict[str, int]
    sources: dict[str, int]
    evidence: list[str]


class SynthesisBuilder:
    """Build Phase 3 PM synthesis from Gemini-processed reviews."""

    def build(self, reviews: list[Review]) -> dict[str, Any]:
        analyzer = InsightAnalyzer()
        answers = analyzer.answer_discovery_questions(reviews)
        return {
            "summary": self._summary(reviews),
            "theme_dashboard": [theme.__dict__ for theme in self._theme_dashboard(reviews)],
            "segment_to_need_matrix": self._segment_matrix(reviews),
            "question_answers": {
                key: {
                    "question": answer.question,
                    "answer": answer.answer,
                    "evidence_count": answer.evidence_count,
                    "top_categories": answer.top_categories,
                    "sample_quotes": answer.sample_quotes,
                }
                for key, answer in answers.items()
            },
            "rag_ready_records": [self._rag_record(review) for review in reviews],
        }

    def to_markdown(self, synthesis: dict[str, Any]) -> str:
        lines = ["# Phase 3: Review Discovery Synthesis", ""]
        summary = synthesis["summary"]
        lines.extend(
            [
                "## Summary",
                f"- Reviews synthesized: {summary['review_count']}",
                f"- Sources: {', '.join(summary['sources']) if summary['sources'] else 'None'}",
                f"- Themes: {summary['theme_count']}",
                "",
                "## Theme Dashboard",
                "| Theme | Count | Sentiment | Sources | Evidence |",
                "|---|---:|---|---|---|",
            ]
        )
        for theme in synthesis["theme_dashboard"]:
            sentiment = ", ".join(f"{k}: {v}" for k, v in theme["sentiment"].items())
            sources = ", ".join(f"{k}: {v}" for k, v in theme["sources"].items())
            evidence = "<br>".join(theme["evidence"][:2])
            lines.append(f"| {theme['theme']} | {theme['count']} | {sentiment} | {sources} | {evidence} |")

        lines.extend(
            [
                "",
                "## Segment-To-Need Matrix",
                "| Segment | Core Frustration | Underlying Need | Evidence Count |",
                "|---|---|---|---:|",
            ]
        )
        for row in synthesis["segment_to_need_matrix"]:
            lines.append(
                f"| {row['segment']} | {row['core_frustration']} | {row['underlying_need']} | {row['evidence_count']} |"
            )

        lines.extend(["", "## Discovery Question Answers"])
        for answer in synthesis["question_answers"].values():
            lines.extend(
                [
                    f"### {answer['question']}",
                    answer["answer"],
                    f"- Evidence count: {answer['evidence_count']}",
                    "",
                ]
            )

        lines.extend(
            [
                "## RAG-Ready Records",
                "Each processed review is exported as a compact record with source, theme, segment, sentiment, quote, and text for future vector indexing.",
            ]
        )
        return "\n".join(lines).strip() + "\n"

    def _summary(self, reviews: list[Review]) -> dict[str, Any]:
        themes = {self._theme_for(review) for review in reviews}
        sources = sorted({review.source for review in reviews})
        return {"review_count": len(reviews), "theme_count": len(themes), "sources": sources}

    def _theme_dashboard(self, reviews: list[Review]) -> list[ThemeSummary]:
        grouped: dict[str, list[Review]] = defaultdict(list)
        for review in reviews:
            grouped[self._theme_for(review)].append(review)

        summaries = []
        for theme, theme_reviews in grouped.items():
            summaries.append(
                ThemeSummary(
                    theme=theme,
                    count=len(theme_reviews),
                    sentiment=dict(Counter(review.sentiment or "unknown" for review in theme_reviews)),
                    sources=dict(Counter(review.source for review in theme_reviews)),
                    evidence=[self._evidence_for(review) for review in theme_reviews[:3]],
                )
            )
        return sorted(summaries, key=lambda item: item.count, reverse=True)

    def _segment_matrix(self, reviews: list[Review]) -> list[dict[str, Any]]:
        templates = {
            "niche_listener": ("Niche listeners", "Pushed to generic safe-adjacent recommendations", "Depth within niche, not broad genre drift"),
            "power_user": ("Power users", "Recommendations feel learned-out or repetitive", "Fresh signal after taste is already well learned"),
            "casual_listener": ("Casual listeners", "Passive repeat listening with low discovery effort", "Low-friction discovery nudges"),
            "international_user": ("International users", "Local bias limits cross-cultural discovery", "Cross-cultural exploration controls"),
            "unknown": ("Unclear segment", "Discovery pain exists but segment signal is weak", "More source or interview context"),
        }
        counts = Counter(self._segment_for(review) for review in reviews)
        rows = []
        for key, count in counts.most_common():
            segment, frustration, need = templates.get(key, templates["unknown"])
            rows.append(
                {
                    "segment": segment,
                    "core_frustration": frustration,
                    "underlying_need": need,
                    "evidence_count": count,
                }
            )
        return rows

    def _rag_record(self, review: Review) -> dict[str, Any]:
        return {
            "id": review.id,
            "source": review.source,
            "source_id": review.source_id,
            "theme": self._theme_for(review),
            "categories": review.categories,
            "sentiment": review.sentiment,
            "segment": self._segment_for(review),
            "quote": self._evidence_for(review),
            "text": review.text,
        }

    def _theme_for(self, review: Review) -> str:
        if review.theme:
            return review.theme
        if review.categories:
            return review.categories[0].replace("_", " ")
        return "uncategorized feedback"

    def _segment_for(self, review: Review) -> str:
        if review.user_segment_signal:
            return review.user_segment_signal.lower().replace(" ", "_")
        text = review.text.lower()
        if "niche" in text or "genre" in text:
            return "niche_listener"
        if "every day" in text or "power" in text:
            return "power_user"
        if "country" in text or "international" in text:
            return "international_user"
        return "unknown"

    def _evidence_for(self, review: Review) -> str:
        quote = review.representative_quote or review.text
        cleaned = quote.replace("\n", " ").strip()
        return cleaned[:180] + "..." if len(cleaned) > 180 else cleaned
