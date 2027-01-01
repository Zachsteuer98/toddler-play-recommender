"""Cold-start policy: hard rules, then a transparent weighted score.

Rules answer "is this acceptable right now?" and can never be outvoted by a model or by
exploration. The score answers "how good a fit is it?" as a weighted mean of components in [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

from .history import HistoryState
from .schema import Activity, Context, RhythmSlot, ValidationError, Weather

MIN_PLAY_MINUTES = 5
MAX_PRE_BED_ENERGY = 2

_OUTDOOR_FIT: Mapping[Weather, float] = {
    Weather.CLEAR: 1.0,
    Weather.CLOUDY: 0.9,
    Weather.SNOW: 0.5,
    Weather.HOT: 0.4,
    Weather.COLD: 0.4,
    Weather.RAIN: 0.3,
    Weather.SEVERE: 0.0,
}


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Relative weights of the score components."""

    energy_match: float = 0.20
    time_fit: float = 0.15
    parent_load: float = 0.20
    weather_fit: float = 0.10
    history: float = 0.25
    novelty: float = 0.10

    def __post_init__(self) -> None:
        values = list(self.as_dict().values())
        if any(not math.isfinite(value) or value < 0 for value in values) or sum(values) <= 0:
            raise ValidationError("score weights must be finite, non-negative and not all zero")

    def as_dict(self) -> dict[str, float]:
        """Return weights keyed by component name."""
        return {item.name: float(getattr(self, item.name)) for item in fields(self)}


DEFAULT_SCORE_WEIGHTS = ScoreWeights()


def rule_violations(activity: Activity, context: Context) -> tuple[str, ...]:
    """Return the reasons this activity is ruled out; empty means eligible."""
    reasons: list[str] = []
    if not activity.min_age_months <= context.child_age_months <= activity.max_age_months:
        reasons.append("outside the activity's age range")
    if context.slot is not RhythmSlot.ANY and context.slot not in activity.slots:
        reasons.append(f"not suited to the {context.slot.value} slot")
    if activity.outdoor and context.weather is Weather.SEVERE:
        reasons.append("severe weather rules out outdoor play")
    if activity.setup_minutes + MIN_PLAY_MINUTES > context.available_minutes:
        reasons.append("not enough time to set up and play")
    if context.slot is RhythmSlot.PRE_BED_INSTRUMENT and activity.energy > MAX_PRE_BED_ENERGY:
        reasons.append("too energetic before bed")
    if activity.close_supervision and context.parent_energy == 1:
        reasons.append("needs close supervision while the parent is exhausted")
    return tuple(reasons)


def score_components(
    activity: Activity, context: Context, history: HistoryState
) -> dict[str, float]:
    """Return every component in [0, 1], higher being better."""
    needed = activity.setup_minutes + activity.typical_minutes
    demand = 0.7 * activity.parent_effort + 0.3 * activity.mess
    if activity.outdoor:
        weather_fit = _OUTDOOR_FIT[context.weather]
    else:
        weather_fit = 0.6 if context.weather is Weather.CLEAR else 0.9
    days = history.days_since(activity, context.timestamp)
    return {
        "energy_match": 1 - abs(activity.energy - context.child_energy) / 4,
        "time_fit": min(1.0, context.available_minutes / needed),
        "parent_load": 1 - max(0.0, demand - context.parent_energy) / 4,
        "weather_fit": weather_fit,
        "history": history.activity_mean(activity),
        "novelty": 1.0 if days is None else 1 - math.exp(-days / 3),
    }


def weighted_score(
    components: Mapping[str, float], weights: ScoreWeights = DEFAULT_SCORE_WEIGHTS
) -> float:
    """Return the weighted mean of the components, in [0, 1]."""
    named = weights.as_dict()
    return sum(named[key] * components[key] for key in named) / sum(named.values())
