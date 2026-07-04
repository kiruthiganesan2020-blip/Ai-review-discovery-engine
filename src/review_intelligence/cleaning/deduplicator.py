from __future__ import annotations

import hashlib
from typing import Callable

from rapidfuzz import fuzz, process


class ReviewDeduplicator:
    """Removes exact and near-duplicate reviews using content hashing and fuzzy matching."""

    def __init__(self, similarity_threshold: float = 0.95):
        """
        Args:
            similarity_threshold: Fuzzy match ratio (0-1) for near-duplicate detection.
        """
        self.similarity_threshold = similarity_threshold

    def deduplicate(
        self, reviews: list[str], key_func: Callable[[str], str] | None = None
    ) -> list[int]:
        """
        Identify duplicate and near-duplicate reviews.

        Args:
            reviews: List of review texts to deduplicate.
            key_func: Optional function to extract comparison key from each review.

        Returns:
            List of indices to keep (non-duplicate reviews).
        """
        if not reviews:
            return []

        # Use provided key function or identity
        texts = [key_func(r) if key_func else r for r in reviews]

        # Step 1: Remove exact duplicates via content hash
        exact_dupe_indices = self._remove_exact_duplicates(texts)

        # Step 2: Remove near-duplicates via fuzzy matching
        near_dupe_indices = self._remove_near_duplicates(
            [texts[i] for i in exact_dupe_indices]
        )

        # Map back to original indices
        return [exact_dupe_indices[i] for i in near_dupe_indices]

    def _remove_exact_duplicates(self, texts: list[str]) -> list[int]:
        """Remove exact duplicates using SHA256 hash."""
        seen_hashes = set()
        unique_indices = []

        for idx, text in enumerate(texts):
            # Create hash of normalized text
            text_hash = hashlib.sha256(text.lower().encode()).hexdigest()
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique_indices.append(idx)

        return unique_indices

    def _remove_near_duplicates(self, texts: list[str]) -> list[int]:
        """Remove near-duplicates using rapidfuzz similarity scoring."""
        if len(texts) <= 1:
            return list(range(len(texts)))

        keep_indices = [0]  # Always keep the first item

        for i in range(1, len(texts)):
            current_text = texts[i]
            is_duplicate = False

            # Compare against all kept items
            for kept_idx in keep_indices:
                kept_text = texts[kept_idx]
                similarity = fuzz.ratio(current_text, kept_text) / 100.0

                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                keep_indices.append(i)

        return keep_indices
