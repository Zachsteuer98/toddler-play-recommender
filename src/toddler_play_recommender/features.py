"""Feature engineering for the supervised models.

One row is one (context, activity) pair. Rows contain only pre-decision information: context,
catalogue attributes, their interactions and point-in-time history. ``activity_id`` is not a
feature, since memorising ids generalises badly on small logs; history carries that signal.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from .history import HistoryState, replay
from .reward import DEFAULT_REWARD_WEIGHTS, RewardWeights
from .schema import Activity, Category, Context, PlayEvent, RhythmSlot, Weather
from .scoring import score_components

NEVER_PLAYED_DAYS = 60.0


def feature_row(activity: Activity, context: Context, history: HistoryState) -> dict[str, float]:
    """Build one feature row with a fixed, deterministic set of columns."""
    hour = context.timestamp.hour + context.timestamp.minute / 60
    days = history.days_since(activity, context.timestamp)
    parts = score_components(activity, context, history)
    row = {
        "child_age_months": context.child_age_months,
        "child_energy": context.child_energy,
        "parent_energy": context.parent_energy,
        "available_minutes": context.available_minutes,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "is_weekend": context.timestamp.weekday() >= 5,
        "activity_outdoor": activity.outdoor,
        "activity_energy": activity.energy,
        "activity_typical_minutes": activity.typical_minutes,
        "activity_setup_minutes": activity.setup_minutes,
        "activity_mess": activity.mess,
        "activity_parent_effort": activity.parent_effort,
        "energy_match": parts["energy_match"],
        "time_fit": parts["time_fit"],
        "parent_load": parts["parent_load"],
        "weather_fit": parts["weather_fit"],
        "history_activity_mean": parts["history"],
        "history_category_mean": history.category_mean(activity),
        "history_activity_count": history.activity_count(activity),
        "history_days_since": NEVER_PLAYED_DAYS if days is None else min(days, NEVER_PLAYED_DAYS),
    }
    row.update({f"weather_{item.value}": context.weather is item for item in Weather})
    row.update({f"slot_{item.value}": context.slot is item for item in RhythmSlot})
    row.update({f"category_{item.value}": activity.category is item for item in Category})
    return {name: float(value) for name, value in row.items()}


def candidate_frame(
    activities: Iterable[Activity], context: Context, history: HistoryState
) -> pd.DataFrame:
    """Build features for scoring several activities in one context."""
    return pd.DataFrame([feature_row(activity, context, history) for activity in activities])


def training_frame(
    events: Sequence[PlayEvent],
    catalogue: Mapping[str, Activity],
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> tuple[pd.DataFrame, list[PlayEvent]]:
    """Return point-in-time features and the events they belong to, in chronological order."""
    rows: list[dict[str, float]] = []
    ordered: list[PlayEvent] = []
    for event, activity, history in replay(events, catalogue, weights):
        rows.append(feature_row(activity, event.context, history))
        ordered.append(event)
    return pd.DataFrame(rows), ordered
