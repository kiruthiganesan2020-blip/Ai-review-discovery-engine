from __future__ import annotations

import json
import logging
import time
from typing import Any

from review_intelligence.enrichment.categories import ALL_CATEGORIES, ReviewCategory, Sentiment
from review_intelligence.enrichment.prompts import get_system_prompt, get_user_prompt

logger = logging.getLogger(__name__)


class LLMTagger:
    """Tags reviews with categories and sentiment using Gemini or another LLM provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        provider: str = "gemini",
        batch_size: int = 20,
        max_retries: int = 3,
        temperature: float = 0.1,
    ):
        """
        Args:
            api_key: Provider API key.
            model: Model name to use for categorization.
            provider: LLM provider ('gemini' or 'openai').
            batch_size: Number of reviews to process per API call.
            max_retries: Maximum number of retries on API errors.
            temperature: Sampling temperature for the LLM.
        """
        self.provider = provider.lower()
        self.api_key = api_key
        self.client = self._create_client()
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.temperature = temperature

    def _create_client(self) -> Any:
        if self.provider == "gemini":
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("google-genai is required when enrichment.provider=gemini") from exc
            return genai.Client(api_key=self.api_key)

        if self.provider == "openai":
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("openai is required when enrichment.provider=openai") from exc
            return OpenAI(api_key=self.api_key)

        raise ValueError(f"Unsupported enrichment provider: {self.provider}")

    def tag_reviews(self, reviews: list[str]) -> list[dict[str, Any]]:
        """
        Tag a batch of reviews with categories and sentiment.

        Args:
            reviews: List of review texts to tag.

        Returns:
            List of tagging results, each containing categories, sentiment, confidence, and reasoning.
        """
        all_results = []

        for i in range(0, len(reviews), self.batch_size):
            batch = reviews[i : i + self.batch_size]
            logger.info(f"Tagging batch {i // self.batch_size + 1}: {len(batch)} reviews")

            batch_results = self._tag_batch_with_retry(batch)
            all_results.extend(batch_results)

            # Small delay to avoid rate limiting
            if i + self.batch_size < len(reviews):
                time.sleep(0.5)

        return all_results

    def _tag_batch_with_retry(self, batch: list[str]) -> list[dict[str, Any]]:
        """Tag a batch with retry logic."""
        last_error = None

        for attempt in range(self.max_retries):
            try:
                return self._tag_batch(batch)
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Tagging attempt {attempt + 1}/{self.max_retries} failed: {e}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))  # Exponential backoff

        raise RuntimeError(f"Failed to tag batch after {self.max_retries} attempts") from last_error

    def _tag_batch(self, batch: list[str]) -> list[dict[str, Any]]:
        """Tag a single batch of reviews."""
        system_prompt = get_system_prompt()
        user_prompt = get_user_prompt(batch)

        if self.provider == "gemini":
            return self._tag_batch_gemini(system_prompt, user_prompt)
        return self._tag_batch_openai(system_prompt, user_prompt)

    def _tag_batch_openai(self, system_prompt: str, user_prompt: str) -> list[dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        return self._parse_and_validate(content)

    def _tag_batch_gemini(self, system_prompt: str, user_prompt: str) -> list[dict[str, Any]]:
        prompt = f"{system_prompt}\n\n{user_prompt}\n\nReturn only valid JSON."
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "temperature": self.temperature,
                "response_mime_type": "application/json",
            },
        )
        return self._parse_and_validate(response.text)

    def _parse_and_validate(self, content: str) -> list[dict[str, Any]]:
        parsed = json.loads(content)

        # Handle both single object and array responses
        if isinstance(parsed, list):
            results = parsed
        else:
            results = [parsed]

        # Validate and normalize results
        validated_results = []
        for result in results:
            validated = self._validate_result(result)
            validated_results.append(validated)

        return validated_results

    def _validate_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize a tagging result."""
        categories = result.get("categories", [])
        sentiment = result.get("sentiment", "neutral")
        confidence = result.get("confidence", 0.5)
        reasoning = result.get("reasoning", "")
        theme = result.get("theme")
        feature_mentioned = result.get("feature_mentioned")
        user_segment_signal = result.get("user_segment_signal")
        discovery_pain_point = result.get("discovery_pain_point")
        representative_quote = result.get("representative_quote")

        # Validate categories
        valid_categories = []
        for cat in categories:
            if cat in ALL_CATEGORIES:
                valid_categories.append(cat)
            else:
                logger.warning(f"Invalid category '{cat}', using 'other' instead")
                valid_categories.append("other")

        if not valid_categories:
            valid_categories = ["other"]

        # Validate sentiment
        valid_sentiments = ["positive", "negative", "neutral", "mixed"]
        if sentiment not in valid_sentiments:
            logger.warning(f"Invalid sentiment '{sentiment}', using 'neutral' instead")
            sentiment = "neutral"

        # Clamp confidence
        confidence = max(0.0, min(1.0, float(confidence)))

        return {
            "categories": valid_categories,
            "sentiment": sentiment,
            "confidence": confidence,
            "theme": str(theme).strip() if theme else None,
            "feature_mentioned": str(feature_mentioned).strip() if feature_mentioned else None,
            "user_segment_signal": str(user_segment_signal).strip() if user_segment_signal else None,
            "discovery_pain_point": str(discovery_pain_point).strip() if discovery_pain_point else None,
            "representative_quote": str(representative_quote).strip() if representative_quote else None,
            "reasoning": reasoning,
        }
