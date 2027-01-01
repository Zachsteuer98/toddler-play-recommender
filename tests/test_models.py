from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from toddler_play_recommender.features import training_frame
from toddler_play_recommender.models import (
    InsufficientDataError,
    _running_activity_means,
    load_model,
    save_model,
    select_model_kind,
    temporal_cut,
    train_model,
)
from toddler_play_recommender.schema import ValidationError


def test_features_never_see_the_future(events, catalogue):
    """Rewriting every later outcome must not change earlier feature rows."""
    cut = 60
    altered = [
        *events[:cut],
        *(
            replace(e, enjoyment=1, engagement_minutes=0.0, repeat_requested=False, parent_stress=5)
            for e in events[cut:120]
        ),
    ]
    original, _ = training_frame(events[:120], catalogue)
    changed, _ = training_frame(altered, catalogue)
    # Row `cut` itself is included: an event must not see its own outcome either.
    pd.testing.assert_frame_equal(original.iloc[: cut + 1], changed.iloc[: cut + 1])
    assert not original.iloc[cut + 1 :].equals(changed.iloc[cut + 1 :])


def test_history_is_isolated_by_timestamp_and_child(make_event, make_context, catalogue):
    first = make_event("e1")
    later = first.context.timestamp + timedelta(hours=1)
    log = [
        first,
        make_event("e2"),  # same timestamp as e1
        make_event("e3", timestamp=later, child_key="child-2"),
        make_event("e4", timestamp=later),
    ]
    frame, ordered = training_frame(list(reversed(log)), catalogue)
    assert [e.event_id for e in ordered] == ["e1", "e2", "e3", "e4"]
    assert frame["history_activity_count"].tolist() == [0, 0, 0, 2]


def test_temporal_cut_keeps_ties_together(make_event):
    first = make_event("e0")
    tied = first.context.timestamp + timedelta(hours=1)
    log = [first, *(make_event(f"e{i}", timestamp=tied) for i in range(1, 4))]
    assert [temporal_cut(log, i) for i in range(5)] == [0, 1, 1, 1, 4]


def test_running_baseline_uses_only_earlier_events(events):
    y = np.arange(30, dtype=float)
    altered = y.copy()
    altered[25:] = -100
    before = _running_activity_means(events[:30], y, 20)
    after = _running_activity_means(events[:30], altered, 20)
    np.testing.assert_array_equal(before[:6], after[:6])


@pytest.mark.parametrize(
    ("n", "kind"),
    [
        (49, None),
        (50, "decision_tree"),
        (199, "decision_tree"),
        (200, "random_forest"),
        (499, "random_forest"),
        (500, "hist_gradient_boosting"),
    ],
)
def test_model_kind_follows_data_volume(n, kind):
    assert select_model_kind(n) == kind


def test_decision_tree_is_shallow_readable_and_deterministic(events, activities):
    first = train_model(events[:120], activities)
    second = train_model(list(reversed(events[:120])), activities)
    assert first.card == second.card
    assert first.card.kind == "decision_tree"
    assert 1 <= first.estimator.get_depth() <= 5
    assert "|---" in first.rules_text()


@pytest.mark.parametrize("target", ["enjoyment", "engagement_minutes", "repeat_requested"])
def test_other_targets_train(events, activities, target):
    card = train_model(events[:80], activities, target=target, backtest_folds=1).card
    assert card.target == target and card.n_train + card.n_test == 80


def test_card_compares_baselines(promoted_model):
    card = promoted_model.card
    assert set(card.holdout) == {"model", "baseline_global_mean", "baseline_activity_mean"}
    assert card.holdout["model"]["mae"] < card.holdout["baseline_activity_mean"]["mae"]


def test_training_guards(events, activities):
    with pytest.raises(InsufficientDataError):
        train_model(events[:49], activities)
    with pytest.raises(ValidationError, match="kind"):
        train_model(events[:60], activities, kind="neural_network")
    with pytest.raises(ValidationError, match="target"):
        train_model(events[:60], activities, target="mood")


def test_save_and_load(promoted_model, events, catalogue, tmp_path):
    card_path = save_model(promoted_model, tmp_path / "nested" / "model.joblib")
    loaded = load_model(tmp_path / "nested" / "model.joblib")
    frame, _ = training_frame(events[:20], catalogue)
    np.testing.assert_array_equal(loaded.predict(frame), promoted_model.predict(frame))
    assert loaded.card == promoted_model.card
    text = card_path.read_text()
    assert "syn-" not in text and "2025" not in text and "child-1" not in text
