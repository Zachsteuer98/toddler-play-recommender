import numpy as np
import pytest

from toddler_play_recommender.bandit import SHARED_FEATURES, LinearThompsonBandit
from toddler_play_recommender.schema import ValidationError

NEUTRAL = dict.fromkeys(SHARED_FEATURES, 0.5)
ARMS = [("a", NEUTRAL), ("b", NEUTRAL)]


def test_posterior_learns_and_uncertainty_shrinks():
    bandit = LinearThompsonBandit(["a", "b"])
    prior_mean, prior_std = bandit.estimate(ARMS)
    np.testing.assert_allclose(prior_mean, 0.5)
    for _ in range(30):
        bandit.update("a", NEUTRAL, 0.9)
    mean, std = bandit.estimate(ARMS)
    assert mean[0] == pytest.approx(0.9, abs=0.02)
    assert std[0] < std[1] < prior_std[1]


def test_context_effects_transfer_between_activities():
    bandit = LinearThompsonBandit(["a", "b"])
    good, bad = {**NEUTRAL, "energy_match": 1.0}, {**NEUTRAL, "energy_match": 0.0}
    for _ in range(30):
        bandit.update("a", good, 0.9)
        bandit.update("a", bad, 0.1)
    mean, _ = bandit.estimate([("b", good), ("b", bad)])
    assert mean[0] > mean[1] + 0.3


def test_sampling_is_seeded_and_matches_the_posterior():
    bandit = LinearThompsonBandit(["a", "b"])
    bandit.update("a", NEUTRAL, 0.8)
    np.testing.assert_array_equal(
        bandit.sample(ARMS, np.random.default_rng(1)), bandit.sample(ARMS, np.random.default_rng(1))
    )
    rng = np.random.default_rng(0)
    draws = np.array([bandit.sample(ARMS, rng) for _ in range(4000)])
    mean, std = bandit.estimate(ARMS)
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.03)
    np.testing.assert_allclose(draws.std(axis=0), std, atol=0.03)


def test_thompson_sampling_converges_on_the_better_arm():
    rng = np.random.default_rng(3)
    bandit = LinearThompsonBandit(["a", "b"])
    truth, picks = (0.4, 0.7), []
    for _ in range(300):
        choice = int(np.argmax(bandit.sample(ARMS, rng)))
        picks.append(choice)
        bandit.update(
            ARMS[choice][0], NEUTRAL, float(np.clip(rng.normal(truth[choice], 0.2), 0, 1))
        )
    assert np.mean(picks[-100:]) > 0.9


def test_replay_and_guards(events, catalogue):
    assert LinearThompsonBandit.from_events(events[:30], catalogue).n_updates == 30
    bandit = LinearThompsonBandit(["a"])
    with pytest.raises(ValidationError, match="unknown"):
        bandit.update("zzz", NEUTRAL, 0.5)
    with pytest.raises(ValidationError, match="reward"):
        bandit.update("a", NEUTRAL, 1.5)
