"""The single definition of "that went well", shared by scoring, models and the bandit.

    utility = w_enjoy * enjoyment + w_engage * engagement + w_repeat * repeat - w_stress * stress

Each term is first scaled to [0, 1]. The utility is then shifted and scaled to [0, 1], which leaves
every ranking unchanged but lets rewards be blended with rule scores.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass

from .schema import Activity, PlayEvent, ValidationError


@dataclass(frozen=True, slots=True)
class RewardWeights:
    """Relative importance of each outcome. ``parent_stress`` is subtracted."""

    enjoyment: float = 0.45
    engagement: float = 0.25
    repeat: float = 0.15
    parent_stress: float = 0.15

    def __post_init__(self) -> None:
        values = astuple(self)
        if any(not math.isfinite(value) or value < 0 for value in values) or sum(values) <= 0:
            raise ValidationError("reward weights must be finite, non-negative and not all zero")


DEFAULT_REWARD_WEIGHTS = RewardWeights()


def engagement_fraction(event: PlayEvent, activity: Activity) -> float:
    """Engagement relative to what was achievable, capped at 1.

    Raw minutes would favour inherently long activities, and would penalise a session that was cut
    short only because little time was available.
    """
    achievable = min(activity.typical_minutes, event.context.available_minutes)
    return min(1.0, event.engagement_minutes / achievable)


def compute_reward(
    event: PlayEvent, activity: Activity, weights: RewardWeights = DEFAULT_REWARD_WEIGHTS
) -> float:
    """Return the utility of one event, in [0, 1]."""
    if event.activity_id != activity.activity_id:
        raise ValidationError("event and activity do not match")
    utility = (
        weights.enjoyment * (event.enjoyment - 1) / 4
        + weights.engagement * engagement_fraction(event, activity)
        + weights.repeat * float(event.repeat_requested)
        - weights.parent_stress * (event.parent_stress - 1) / 4
    )
    return (utility + weights.parent_stress) / sum(astuple(weights))
