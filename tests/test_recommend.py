from dataclasses import replace
from datetime import timedelta

import pytest

from toddler_play_recommender.recommend import Recommender, RecommenderConfig
from toddler_play_recommender.reward import RewardWeights
from toddler_play_recommender.schema import RhythmSlot, ValidationError, Weather
from toddler_play_recommender.scoring import rule_violations


def ids(result):
    return [rec.activity_id for rec in result.recommendations]


def test_cold_start_is_ranked_and_explained(activities, make_context):
    result = Recommender(activities).recommend(make_context(), explore=False)
    assert result.strategy == "rules" and result.n_events == 0
    assert [rec.rank for rec in result.recommendations] == [1, 2, 3]
    scores = [rec.score for rec in result.recommendations]
    assert scores == sorted(scores, reverse=True)
    for rec in result.recommendations:
        assert "not tried yet" in rec.reasons
        assert rec.exploration_bonus == 0 and not rec.is_exploration


def test_rules_always_win_over_exploration(activities, catalogue, make_context):
    recommender = Recommender(activities, config=RecommenderConfig(exploration_scale=50))
    for day in range(20):
        base = make_context(weather=Weather.SEVERE, parent_energy=1)
        context = replace(base, timestamp=base.timestamp + timedelta(days=day))
        result = recommender.recommend(context, top_k=len(activities))
        assert result.recommendations
        assert not any(rule_violations(catalogue[i], context) for i in ids(result))
        assert set(ids(result)) | set(result.excluded) == set(catalogue)


def test_exploration_is_reproducible_varied_and_flagged(activities, events, make_context):
    recommender = Recommender(activities, events[:60])
    context = make_context()
    assert recommender.recommend(context) == recommender.recommend(context)
    exploit = set(ids(recommender.recommend(context, explore=False)))
    seen = set()
    for minute in range(30):
        result = recommender.recommend(
            replace(context, timestamp=context.timestamp + timedelta(minutes=minute))
        )
        seen.add(tuple(ids(result)))
        for rec in result.recommendations:
            assert 0 <= rec.score <= 1
            if minute == 0:
                assert rec.is_exploration == (rec.activity_id not in exploit)
    assert len(seen) > 1


def test_only_this_childs_past_events_count(activities, events, make_context):
    recommender = Recommender(activities, events)
    early = make_context(timestamp=events[10].context.timestamp)
    assert recommender.recommend(early).n_events == 10
    assert recommender.recommend(make_context(child_key="child-2")).n_events == 0


def test_good_history_raises_an_activity(activities, make_event, make_context):
    now = make_context().timestamp
    log = [
        make_event(
            f"e{i}",
            "shape-puzzle",
            timestamp=now - timedelta(days=30 + i),
            enjoyment=5,
            engagement_minutes=15,
            parent_stress=1,
        )
        for i in range(10)
    ]

    def score(history):
        result = Recommender(activities, history).recommend(
            make_context(), top_k=len(activities), explore=False
        )
        return next(r.score for r in result.recommendations if r.activity_id == "shape-puzzle")

    assert score(log) > score([])


def test_model_is_used_only_when_promoted(activities, events, promoted_model, make_context):
    used = Recommender(activities, events, model=promoted_model).recommend(make_context())
    assert "+model" in used.strategy
    assert all("model_prediction" in rec.components for rec in used.recommendations)
    rejected = replace(promoted_model, card=replace(promoted_model.card, promoted=False))
    ignored = Recommender(activities, events, model=rejected).recommend(make_context())
    assert "+model" not in ignored.strategy


def test_incompatible_models_are_rejected(activities, promoted_model):
    config = RecommenderConfig(reward_weights=RewardWeights(enjoyment=0.9))
    with pytest.raises(ValidationError, match="reward weights"):
        Recommender(activities, model=promoted_model, config=config)
    other = replace(promoted_model, card=replace(promoted_model.card, target="enjoyment"))
    with pytest.raises(ValidationError, match="'reward'"):
        Recommender(activities, model=other)


def test_daily_plan_fills_the_rhythm_without_repeats(activities, catalogue, events, make_context):
    plan = Recommender(activities, events).daily_plan(make_context(child_energy=5))
    assert list(plan) == [
        RhythmSlot.OUTDOOR_ANCHOR,
        RhythmSlot.INDOOR_GAME,
        RhythmSlot.PRE_BED_INSTRUMENT,
    ]
    assert [len(result.recommendations) for result in plan.values()] == [1, 1, 2]
    chosen = [i for result in plan.values() for i in ids(result)]
    assert len(set(chosen)) == 4
    assert all(slot in catalogue[i].slots for slot, r in plan.items() for i in ids(r))


def test_no_eligible_activity_is_not_an_error(activities, make_context):
    result = Recommender(activities).recommend(make_context(child_age_months=2))
    assert result.recommendations == () and len(result.excluded) == len(activities)


def test_unknown_activity_reference_is_rejected(activities, make_event):
    with pytest.raises(ValidationError, match="unknown activity_id"):
        Recommender(activities, [make_event(activity_id="missing")])
