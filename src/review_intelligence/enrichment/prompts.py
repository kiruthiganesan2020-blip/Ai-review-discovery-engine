from __future__ import annotations

from review_intelligence.enrichment.categories import ALL_CATEGORIES, CATEGORY_DESCRIPTIONS


def get_system_prompt() -> str:
    """Return the system prompt for Gemini review extraction."""
    categories_str = "\n".join(
        f"- {cat}: {desc}" for cat, desc in CATEGORY_DESCRIPTIONS.items()
    )
    return f"""You are a product analyst specializing in music streaming apps. Your task is to analyze Spotify user feedback for a Growth PM review discovery engine.

## Categories
{categories_str}

## Instructions
1. Assign one or more categories to each review (multi-label classification).
2. Determine the overall sentiment: positive, negative, neutral, or mixed.
3. Provide a confidence score (0.0 to 1.0) indicating how certain you are of the classification.
4. Extract a concise theme.
5. Extract the product feature or surface mentioned, if any.
6. Infer a user segment signal when present (for example: niche_listener, power_user, casual_listener, international_user, free_user, premium_user, unknown).
7. Extract the discovery pain point in plain language.
8. Select a short representative quote from the review.
9. Include brief reasoning for your categorization.

## Output Format
Return a JSON object with the following structure:
{{
  "categories": ["category1", "category2"],
  "sentiment": "positive|negative|neutral|mixed",
  "confidence": 0.95,
  "theme": "Short theme label",
  "feature_mentioned": "Feature or product surface",
  "user_segment_signal": "Segment signal or unknown",
  "discovery_pain_point": "Plain-language pain point",
  "representative_quote": "Short quote from the review",
  "reasoning": "Brief explanation of why these categories apply"
}}

Only use the exact category names listed above. If a review doesn't fit any category, use "other"."""


def get_user_prompt(reviews: list[str]) -> str:
    """Return the user prompt with batched reviews for classification."""
    reviews_text = "\n\n".join(
        f"Review {i+1}: {review}" for i, review in enumerate(reviews)
    )
    return f"""Classify the following Spotify reviews:

{reviews_text}

Return a JSON array with one object per review, in the same order as the input reviews."""


def get_few_shot_examples() -> str:
    """Return few-shot examples to improve classification accuracy."""
    return """## Examples

Example 1:
Review: "Discover Weekly always repeats the same artists, I'm so tired of it."
Output: {{"categories": ["discovery_friction"], "sentiment": "negative", "confidence": 0.9, "reasoning": "User expresses frustration with repetitive recommendations"}}

Example 2:
Review: "I love how the app helps me find new music every day!"
Output: {{"categories": ["discovery_friction"], "sentiment": "positive", "confidence": 0.95, "reasoning": "User appreciates the discovery feature"}}

Example 3:
Review: "The shuffle button is hard to find, why hide it?"
Output: {{"categories": ["ui_ux_issue"], "sentiment": "negative", "confidence": 0.85, "reasoning": "Usability complaint about UI design"}}

Example 4:
Review: "I wish there was a way to filter by mood when browsing."
Output: {{"categories": ["feature_request"], "sentiment": "neutral", "confidence": 0.8, "reasoning": "User wants a new filtering capability"}}

Example 5:
Review: "Great app but the ads are annoying and the recommendations are off lately."
Output: {{"categories": ["recommendation_distrust"], "sentiment": "mixed", "confidence": 0.75, "reasoning": "Mixed feedback with praise and criticism of recommendations"}}

"""
