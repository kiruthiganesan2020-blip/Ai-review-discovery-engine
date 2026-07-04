from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9_']+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "when",
    "which",
    "why",
    "with",
}


@dataclass(frozen=True)
class RetrievedRecord:
    record: dict[str, Any]
    score: float


class ReviewRAGIndex:
    """Lightweight local retrieval over Phase 3 RAG-ready review records."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self._documents = [self._document_text(record) for record in records]
        self._doc_tokens = [self._tokens(text) for text in self._documents]
        self._idf = self._build_idf(self._doc_tokens)

    @classmethod
    def from_jsonl(cls, input_path: Path) -> ReviewRAGIndex:
        records = []
        with input_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return cls(records)

    def query(self, question: str, top_k: int = 5) -> list[RetrievedRecord]:
        query_tokens = self._tokens(question)
        if not query_tokens:
            return []
        query_vector = self._tfidf(query_tokens)
        scored = []
        for record, tokens in zip(self.records, self._doc_tokens):
            score = self._cosine(query_vector, self._tfidf(tokens))
            if score > 0:
                scored.append(RetrievedRecord(record=record, score=score))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]

    def answer(self, question: str, top_k: int = 5) -> dict[str, Any]:
        retrieved = self.query(question, top_k=top_k)
        themes = Counter(item.record.get("theme") or "unknown" for item in retrieved)
        segments = Counter(item.record.get("segment") or "unknown" for item in retrieved)
        sentiments = Counter(item.record.get("sentiment") or "unknown" for item in retrieved)
        sources = Counter(item.record.get("source") or "unknown" for item in retrieved)

        if not retrieved:
            answer = "No grounded answer found in the current RAG-ready review records."
        else:
            top_themes = ", ".join(theme for theme, _ in themes.most_common(3))
            top_segments = ", ".join(segment.replace("_", " ") for segment, _ in segments.most_common(3))
            top_sentiment = sentiments.most_common(1)[0][0]
            answer = (
                f"The retrieved evidence points to these themes: {top_themes}. "
                f"The affected segment signals are {top_segments}, with dominant sentiment {top_sentiment}. "
                "Use the cited records as grounding for the answer, then validate with more data before making product decisions."
            )

        return {
            "question": question,
            "answer": answer,
            "themes": dict(themes),
            "segments": dict(segments),
            "sentiments": dict(sentiments),
            "sources": dict(sources),
            "evidence": [
                {
                    "id": item.record.get("id"),
                    "source": item.record.get("source"),
                    "theme": item.record.get("theme"),
                    "segment": item.record.get("segment"),
                    "sentiment": item.record.get("sentiment"),
                    "quote": item.record.get("quote"),
                    "score": round(item.score, 4),
                }
                for item in retrieved
            ],
        }

    def answer_markdown(self, result: dict[str, Any]) -> str:
        lines = [
            "# Phase 4: RAG Analyst Answer",
            "",
            f"## Question",
            result["question"],
            "",
            "## Answer",
            result["answer"],
            "",
            "## Evidence",
            "| ID | Source | Theme | Segment | Sentiment | Score | Quote |",
            "|---|---|---|---|---|---:|---|",
        ]
        for item in result["evidence"]:
            lines.append(
                f"| {item['id']} | {item['source']} | {item['theme']} | {item['segment']} | "
                f"{item['sentiment']} | {item['score']} | {item['quote']} |"
            )
        return "\n".join(lines).strip() + "\n"

    def _build_idf(self, documents: list[list[str]]) -> dict[str, float]:
        doc_count = len(documents)
        document_frequency = Counter(token for tokens in documents for token in set(tokens))
        return {
            token: math.log((1 + doc_count) / (1 + count)) + 1
            for token, count in document_frequency.items()
        }

    def _tfidf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        return {
            token: (count / total) * self._idf.get(token, 1.0)
            for token, count in counts.items()
        }

    def _cosine(self, left: dict[str, float], right: dict[str, float]) -> float:
        common = set(left).intersection(right)
        numerator = sum(left[token] * right[token] for token in common)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if not left_norm or not right_norm:
            return 0.0
        return numerator / (left_norm * right_norm)

    def _tokens(self, text: str) -> list[str]:
        return [
            token.lower()
            for token in TOKEN_PATTERN.findall(text)
            if token.lower() not in STOPWORDS
        ]

    def _document_text(self, record: dict[str, Any]) -> str:
        fields = [
            record.get("theme"),
            " ".join(record.get("categories") or []),
            record.get("sentiment"),
            record.get("segment"),
            record.get("quote"),
            record.get("text"),
            record.get("source"),
        ]
        return " ".join(str(field) for field in fields if field)
