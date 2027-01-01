from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from toddler_play_recommender.models import TrainedModel, train_model
from toddler_play_recommender.schema import Activity, Context, PlayEvent, Weather
from toddler_play_recommender.synthetic import synthetic_activities, synthetic_events

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def activities() -> list[Activity]:
    return synthetic_activities()


@pytest.fixture(scope="session")
def catalogue(activities: list[Activity]) -> dict[str, Activity]:
    return {activity.activity_id: activity for activity in activities}


@pytest.fixture(scope="session")
def events() -> list[PlayEvent]:
    return synthetic_events()


@pytest.fixture(scope="session")
def promoted_model(events: list[PlayEvent], activities: list[Activity]) -> TrainedModel:
    model = train_model(events, activities, backtest_folds=1)
    assert model.card.promoted
    return model


@pytest.fixture
def make_context() -> Callable[..., Context]:
    def build(**overrides: Any) -> Context:
        values: dict[str, Any] = {
            "timestamp": datetime(2025, 7, 21, 10),
            "child_age_months": 30,
            "weather": Weather.CLOUDY,
            "child_energy": 3,
            "parent_energy": 3,
            "available_minutes": 45,
        }
        return Context(**{**values, **overrides})

    return build


@pytest.fixture
def make_event(make_context: Callable[..., Context]) -> Callable[..., PlayEvent]:
    def build(
        event_id: str = "e1", activity_id: str = "block-tower", **overrides: Any
    ) -> PlayEvent:
        outcome: dict[str, Any] = {
            "enjoyment": 4,
            "engagement_minutes": 10.0,
            "repeat_requested": True,
            "parent_stress": 2,
        }
        for key in list(outcome):
            if key in overrides:
                outcome[key] = overrides.pop(key)
        return PlayEvent(event_id, activity_id, make_context(**overrides), **outcome)

    return build
