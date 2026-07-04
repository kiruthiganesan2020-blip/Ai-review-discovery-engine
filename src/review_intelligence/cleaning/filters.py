from __future__ import annotations

import re
from typing import Literal

from langdetect import detect, LangDetectException


class ReviewFilter:
    """Filters reviews based on language, length, and spam patterns."""

    def __init__(
        self,
        min_word_count: int = 5,
        language: str = "en",
        spam_patterns: list[str] | None = None,
    ):
        """
        Args:
            min_word_count: Minimum number of words required.
            language: Target language code (e.g., 'en' for English).
            spam_patterns: Regex patterns to identify spam.
        """
        self.min_word_count = min_word_count
        self.language = language
        self.spam_patterns = spam_patterns or self._default_spam_patterns()

    def filter(self, text: str) -> tuple[bool, str | None]:
        """
        Determine if a review passes all filters.

        Args:
            text: Review text to filter.

        Returns:
            Tuple of (passes_filter, rejection_reason).
            If passes_filter is True, rejection_reason is None.
        """
        # Check minimum word count
        word_count = len(text.split())
        if word_count < self.min_word_count:
            return False, f"Too short ({word_count} words < {self.min_word_count})"

        # Check language
        try:
            detected_lang = detect(text)
            if detected_lang != self.language:
                return False, f"Wrong language ({detected_lang} != {self.language})"
        except LangDetectException:
            return False, "Language detection failed"

        # Check for spam patterns
        for pattern in self.spam_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return False, f"Spam pattern matched: {pattern}"

        return True, None

    def _default_spam_patterns(self) -> list[str]:
        """Default regex patterns to identify spam."""
        return [
            r"buy\s+now",
            r"click\s+here",
            r"free\s+download",
        ]
