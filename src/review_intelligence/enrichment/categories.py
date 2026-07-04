from __future__ import annotations

from enum import Enum


class ReviewCategory(str, Enum):
    """Product-relevant categories for Spotify review classification."""

    DISCOVERY_FRICTION = "discovery_friction"
    RECOMMENDATION_DISTRUST = "recommendation_distrust"
    PLAYLIST_FATIGUE = "playlist_fatigue"
    HABIT_LOCKING = "habit_locking"
    FEATURE_REQUEST = "feature_request"
    UI_UX_ISSUE = "ui_ux_issue"
    OTHER = "other"


class Sentiment(str, Enum):
    """Sentiment labels for reviews."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


CATEGORY_DESCRIPTIONS = {
    ReviewCategory.DISCOVERY_FRICTION: "Hard to find new music, repetitive recommendations",
    ReviewCategory.RECOMMENDATION_DISTRUST: "Doesn't trust algorithm picks, recommendations feel wrong",
    ReviewCategory.PLAYLIST_FATIGUE: "Bored with existing playlists, playlists feel stale",
    ReviewCategory.HABIT_LOCKING: "Repeats same songs intentionally, stuck in listening habits",
    ReviewCategory.FEATURE_REQUEST: "Wants a new capability or feature",
    ReviewCategory.UI_UX_ISSUE: "Interface or usability complaint",
    ReviewCategory.OTHER: "Doesn't fit above categories",
}


ALL_CATEGORIES = [cat.value for cat in ReviewCategory]
