"""Recommend toddler play activities from event-level play logs."""

from .recommend import RecommendationResult, Recommender, RecommenderConfig
from .schema import (
    Activity,
    Context,
    PlayEvent,
    Recommendation,
    RhythmSlot,
    ValidationError,
    Weather,
)

__version__ = "0.1.0"

__all__ = [
    "Activity",
    "Context",
    "PlayEvent",
    "Recommendation",
    "RecommendationResult",
    "Recommender",
    "RecommenderConfig",
    "RhythmSlot",
    "ValidationError",
    "Weather",
    "__version__",
]
