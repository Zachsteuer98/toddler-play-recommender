"""Contextual bandit: linear Thompson sampling with a shared model across activities.

The reward is :func:`toddler_play_recommender.reward.compute_reward`, so the bandit optimises
exactly what the supervised models predict. The model is Bayesian linear regression:

    reward - 0.5 = theta . x + noise,    x = [1, context-fit components, one-hot activity]

Shared components transfer learning between activities, while the one-hot offset tracks uncertainty
for each activity. Rarely tried activities therefore have wide posteriors and get explored, and
exploration fades on its own as evidence arrives.

The event log is the source of truth: state is rebuilt by replay rather than persisted, so changing
the catalogue or the reward weights never requires a migration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .history import PRIOR_MEAN, replay
from .reward import DEFAULT_REWARD_WEIGHTS, RewardWeights, compute_reward
from .schema import Activity, PlayEvent, ValidationError
from .scoring import score_components

FloatArray = NDArray[np.float64]

# "history" is excluded because the posterior already represents past rewards.
SHARED_FEATURES: tuple[str, ...] = (
    "energy_match",
    "time_fit",
    "parent_load",
    "weather_fit",
    "novelty",
)


class LinearThompsonBandit:
    """Thompson sampling over activities with a Gaussian linear reward model."""

    def __init__(
        self,
        activity_ids: Sequence[str],
        *,
        prior_precision: float = 1.0,
        noise_std: float = 0.25,
    ) -> None:
        if not activity_ids or len(set(activity_ids)) != len(activity_ids):
            raise ValidationError("activity_ids must be unique and non-empty")
        if prior_precision <= 0 or noise_std <= 0:
            raise ValidationError("prior_precision and noise_std must be positive")
        offset = 1 + len(SHARED_FEATURES)
        self._arm = {activity_id: offset + i for i, activity_id in enumerate(activity_ids)}
        self._dim = offset + len(activity_ids)
        self._noise_std = noise_std
        self._precision: FloatArray = np.eye(self._dim) * prior_precision
        self._moment: FloatArray = np.zeros(self._dim)
        self.n_updates = 0

    @classmethod
    def from_events(
        cls,
        events: Sequence[PlayEvent],
        catalogue: Mapping[str, Activity],
        weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    ) -> LinearThompsonBandit:
        """Rebuild the posterior by replaying a log chronologically."""
        bandit = cls(sorted(catalogue))
        for event, activity, history in replay(events, catalogue, weights):
            components = score_components(activity, event.context, history)
            reward = compute_reward(event, activity, weights)
            bandit.update(activity.activity_id, components, reward)
        return bandit

    def vector(self, activity_id: str, components: Mapping[str, float]) -> FloatArray:
        """Encode one (context, activity) pair."""
        if activity_id not in self._arm:
            raise ValidationError(f"unknown activity_id: {activity_id}")
        x: FloatArray = np.zeros(self._dim)
        x[0] = 1.0
        for i, name in enumerate(SHARED_FEATURES, start=1):
            x[i] = components[name] - 0.5
        x[self._arm[activity_id]] = 1.0
        return x

    def update(self, activity_id: str, components: Mapping[str, float], reward: float) -> None:
        """Condition the posterior on one observed reward in [0, 1]."""
        if not 0 <= reward <= 1:
            raise ValidationError("reward must be in [0, 1]")
        x = self.vector(activity_id, components)
        self._precision += np.outer(x, x)
        self._moment += (reward - PRIOR_MEAN) * x
        self.n_updates += 1

    def _posterior(self) -> tuple[FloatArray, FloatArray]:
        inverse = np.linalg.inv(self._precision)
        inverse = (inverse + inverse.T) / 2
        return inverse @ self._moment, self._noise_std**2 * inverse

    def estimate(
        self, candidates: Sequence[tuple[str, Mapping[str, float]]]
    ) -> tuple[FloatArray, FloatArray]:
        """Return the posterior mean and standard deviation of each candidate's expected reward."""
        x = np.array([self.vector(*candidate) for candidate in candidates])
        mean, covariance = self._posterior()
        variance = np.einsum("ij,jk,ik->i", x, covariance, x)
        return PRIOR_MEAN + x @ mean, np.sqrt(np.maximum(variance, 0.0))

    def sample(
        self, candidates: Sequence[tuple[str, Mapping[str, float]]], rng: np.random.Generator
    ) -> FloatArray:
        """Draw one plausible reward model and score every candidate with it."""
        x = np.array([self.vector(*candidate) for candidate in candidates])
        mean, covariance = self._posterior()
        # Cholesky keeps draws reproducible; SVD-based sampling has sign ambiguities.
        theta = mean + np.linalg.cholesky(covariance) @ rng.standard_normal(self._dim)
        return PRIOR_MEAN + x @ theta
