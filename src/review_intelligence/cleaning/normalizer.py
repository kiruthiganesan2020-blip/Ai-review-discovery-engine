from __future__ import annotations

import re
from bs4 import BeautifulSoup
import ftfy


class TextNormalizer:
    """Normalizes review text by fixing encoding, stripping HTML, and cleaning whitespace."""

    def __init__(self, remove_urls: bool = True, remove_emojis: bool = False):
        self.remove_urls = remove_urls
        self.remove_emojis = remove_emojis

    def normalize(self, text: str) -> str:
        """Apply all normalization steps to the input text."""
        if not text:
            return ""

        # Fix encoding issues (mojibake)
        text = ftfy.fix_text(text)

        # Strip HTML tags
        text = self._strip_html(text)

        # Remove URLs if configured
        if self.remove_urls:
            text = self._remove_urls(text)

        # Remove emojis if configured
        if self.remove_emojis:
            text = self._remove_emojis(text)

        # Normalize whitespace
        text = self._normalize_whitespace(text)

        return text.strip()

    def _strip_html(self, text: str) -> str:
        """Remove HTML tags using BeautifulSoup."""
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text(separator=" ")

    def _remove_urls(self, text: str) -> str:
        """Remove HTTP/HTTPS URLs."""
        url_pattern = re.compile(
            r"https?://\S+|www\.\S+|\S+\.[a-zA-Z]{2,}(?:/\S*)?", re.IGNORECASE
        )
        return url_pattern.sub("", text)

    def _remove_emojis(self, text: str) -> str:
        """Remove emoji characters."""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )
        return emoji_pattern.sub("", text)

    def _normalize_whitespace(self, text: str) -> str:
        """Collapse multiple whitespace characters into single spaces."""
        return re.sub(r"\s+", " ", text)
