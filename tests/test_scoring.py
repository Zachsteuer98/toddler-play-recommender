from datetime import timedelta

import pytest

from toddler_play_recommender.history import HistoryState
from toddler_play_recommender.reward import RewardWeights, compute_reward
from toddler_play_recommender.schema import RhythmSlot, ValidationError, Weather
from toddler_play_recommender.scoring import (
    ScoreWeights,
    rule_violations,
    score_components,
    weighted_score,
)


def test_reward_spans_zero_to_one(make_event, catalogue):
    blocks = catalogue["block-tower"]
    best = make_event(enjoyment=5, engagement_minutes=60, repeat_requested=True, parent_stress=1)
    worst = make_event(enjoyment=1, engagement_minutes=0, repeat_requested=False, parent_stress=5)
    assert compute_reward(best, blocks) == pytest.approx(1)
    assert compute_reward(worst, blocks) == pytest.approx(0)


@pytest.mark.parametrize(
    ("worse", "better"),
    [
        ({"enjoyment": 2}, {"enjoyment": 4}),
        ({"engagement_minutes": 2}, {"engagement_minutes": 15}),
        ({"repeat_requested": False}, {"repeat_requested": True}),
        ({"parent_stress": 5}, {"parent_stress": 1}),
    ],
)
def test_reward_direction_of_each_outcome(make_event, catalogue, worse, better):
    blocks = catalogue["block-tower"]
    assert compute_reward(make_event(**worse), blocks) < compute_reward(
        make_event(**better), blocks
    )


def test_engagement_is_relative_to_available_time(make_event, catalogue):
    blocks = catalogue["block-tower"]  # 20 typical minutes
    cut_short = make_event(engagement_minutes=10, available_minutes=10)
    full = make_event(engagement_minutes=20, available_minutes=60)
    assert compute_reward(cut_short, blocks) == compute_reward(full, blocks)


@pytest.mark.parametrize("cls", [RewardWeights, ScoreWeights])
def test_weights_are_validated(cls):
    first = next(iter(cls.__dataclass_fields__))
    with pytest.raises(ValidationError):
        cls(**{first: -1})
    with pytest.raises(ValidationError):
        cls(**dict.fromkeys(cls.__dataclass_fields__, 0))


@pytest.mark.parametrize(
    ("activity_id", "context", "expected"),
    [
        ("block-tower", {"child_age_months": 6}, "age range"),
        ("park-climb", {"weather": Weather.SEVERE}, "severe weather"),
        ("park-climb", {"available_minutes": 12}, "not enough time"),
        ("block-tower", {"slot": RhythmSlot.OUTDOOR_ANCHOR}, "slot"),
        ("dance-freeze", {"slot": RhythmSlot.PRE_BED_INSTRUMENT}, "too energetic"),
        ("water-pour", {"parent_energy": 1}, "supervision"),
    ],
)
def test_hard_rules(make_context, catalogue, activity_id, context, expected):
    assert rule_violations(catalogue[activity_id], make_context()) == ()
    assert expected in " ".join(rule_violations(catalogue[activity_id], make_context(**context)))


def test_components_are_bounded_and_match_weights(activities, make_context):
    for weather in Weather:
        for energy in range(1, 6):
            context = make_context(weather=weather, child_energy=energy, parent_energy=energy)
            for activity in activities:
                parts = score_components(activity, context, HistoryState())
                assert set(parts) == set(ScoreWeights().as_dict())
                assert all(0 <= value <= 1 for value in parts.values())
                assert 0 <= weighted_score(parts) <= 1


def test_history_is_shrunk_and_novelty_recovers(make_event, make_context, catalogue):
    blocks = catalogue["block-tower"]
    event = make_event(enjoyment=5, engagement_minutes=20, parent_stress=1)
    history = HistoryState()
    assert history.activity_mean(blocks) == 0.5
    history.observe(event, blocks)
    assert 0.5 < history.activity_mean(blocks) < compute_reward(event, blocks)

    def novelty(days):
        when = event.context.timestamp + timedelta(days=days)
        return score_components(blocks, make_context(timestamp=when), history)["novelty"]

    assert novelty(0) == 0 and novelty(1) < novelty(7) < 1
