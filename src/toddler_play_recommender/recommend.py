"""Recommender facade: rules -> estimates -> exploration -> explanations.

1. Hard rules remove unsuitable activities. Nothing later can bring them back.
2. The rule score, the promoted ML model (if any) and the bandit's posterior mean are blended into
   an exploit score in [0, 1]. The bandit's share grows with the evidence behind it.
3. Thompson sampling perturbs the *ranking* only; the reported score stays honest.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, time

import numpy as np

from .bandit import LinearThompsonBandit
from .features import candidate_frame
from .history import HistoryState, check_events, index_activities
from .models import TrainedModel
from .reward import DEFAULT_REWARD_WEIGHTS, RewardWeights
from .schema import Activity, Context, PlayEvent, Recommendation, RhythmSlot, ValidationError
from .scoring import (
    DEFAULT_SCORE_WEIGHTS,
    ScoreWeights,
    rule_violations,
    score_components,
    weighted_score,
)


@dataclass(frozen=True, slots=True)
class RecommenderConfig:
    """Tunable policy settings."""

    score_weights: ScoreWeights = DEFAULT_SCORE_WEIGHTS
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS
    model_weight: float = 0.5
    max_bandit_weight: float = 0.3
    bandit_half_events: int = 50
    exploration_scale: float = 0.3
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.model_weight, self.max_bandit_weight, self.exploration_scale) < 0:
            raise ValidationError("policy weights must be non-negative")
        if self.model_weight + self.max_bandit_weight > 1:
            raise ValidationError("model_weight + max_bandit_weight must not exceed 1")
        if self.bandit_half_events < 1 or self.seed < 0:
            raise ValidationError("bandit_half_events must be positive and seed non-negative")


@dataclass(frozen=True, slots=True)
class RecommendationResult:
    """Ranked suggestions plus an audit trail."""

    recommendations: tuple[Recommendation, ...]
    excluded: Mapping[str, tuple[str, ...]]
    strategy: str
    n_events: int


@dataclass(frozen=True, slots=True)
class _SlotPlan:
    slot: RhythmSlot
    start: time
    options: int
    max_minutes: int
    max_child_energy: int


# Illustrative defaults, not a prescribed schedule. The last slot offers a choice of two.
_DAILY_RHYTHM: tuple[_SlotPlan, ...] = (
    _SlotPlan(RhythmSlot.OUTDOOR_ANCHOR, time(10), 1, 480, 5),
    _SlotPlan(RhythmSlot.INDOOR_GAME, time(15), 1, 480, 5),
    _SlotPlan(RhythmSlot.PRE_BED_INSTRUMENT, time(19), 2, 20, 2),
)

_POSITIVE = {
    "energy_match": "matches the child's current energy",
    "time_fit": "fits the time available",
    "parent_load": "manageable for the parent right now",
    "weather_fit": "works well in this weather",
    "history": "similar sessions have gone well",
    "novelty": "has not been played recently",
}
_NEGATIVE = {
    "energy_match": "energy level is a mismatch",
    "time_fit": "may need to be cut short",
    "parent_load": "demanding for the parent right now",
    "weather_fit": "weather is not ideal",
    "history": "similar sessions have been lukewarm",
    "novelty": "was played very recently",
}


class Recommender:
    """Recommend activities from a catalogue and an event log."""

    def __init__(
        self,
        activities: Sequence[Activity],
        events: Sequence[PlayEvent] = (),
        *,
        model: TrainedModel | None = None,
        config: RecommenderConfig | None = None,
    ) -> None:
        self.config = config or RecommenderConfig()
        self._catalogue = index_activities(activities)
        if not self._catalogue:
            raise ValidationError("the activity catalogue is empty")
        check_events(events, self._catalogue)
        self._events = tuple(events)
        if model is not None:
            if model.card.target != "reward":
                raise ValidationError("the recommender needs a model trained on 'reward'")
            if model.reward_weights != self.config.reward_weights:
                raise ValidationError("model and recommender use different reward weights; retrain")
        self._model = model if model is not None and model.card.promoted else None

    def recommend(
        self,
        context: Context,
        *,
        top_k: int = 3,
        explore: bool = True,
        exclude: Collection[str] = (),
    ) -> RecommendationResult:
        """Rank eligible activities for one context.

        Only this child's events from before ``context.timestamp`` are used. Results are
        reproducible: exploration noise is seeded by the config seed and the context timestamp.
        """
        if top_k < 1:
            raise ValidationError("top_k must be at least 1")
        cfg = self.config
        past = [
            event
            for event in self._events
            if event.context.child_key == context.child_key
            and event.context.timestamp < context.timestamp
        ]
        history = HistoryState(cfg.reward_weights)
        for event in past:
            history.observe(event, self._catalogue[event.activity_id])

        eligible: list[Activity] = []
        excluded: dict[str, tuple[str, ...]] = {}
        for activity in self._catalogue.values():
            violations = rule_violations(activity, context)
            if activity.activity_id in exclude:
                violations = (*violations, "excluded by request")
            if violations:
                excluded[activity.activity_id] = violations
            else:
                eligible.append(activity)

        strategy = "rules" + ("+model" if self._model else "") + ("+bandit" if past else "")
        if explore:
            strategy += "+exploration"
        if not eligible:
            return RecommendationResult((), excluded, strategy, len(past))

        components = [score_components(activity, context, history) for activity in eligible]
        candidates = [(a.activity_id, c) for a, c in zip(eligible, components, strict=True)]
        rule_scores = np.array([weighted_score(c, cfg.score_weights) for c in components])
        bandit = LinearThompsonBandit.from_events(past, self._catalogue, cfg.reward_weights)
        bandit_means, _ = bandit.estimate(candidates)

        bandit_weight = cfg.max_bandit_weight * len(past) / (len(past) + cfg.bandit_half_events)
        model_weight = cfg.model_weight if self._model else 0.0
        scores = (1 - model_weight - bandit_weight) * rule_scores + bandit_weight * bandit_means
        model_scores = None
        if self._model:
            model_scores = self._model.predict(candidate_frame(eligible, context, history))
            scores = scores + model_weight * model_scores
        scores = np.clip(scores, 0.0, 1.0)

        bonus = np.zeros(len(eligible))
        if explore:
            rng = np.random.default_rng([cfg.seed, _timestamp_seed(context.timestamp)])
            bonus = cfg.exploration_scale * (bandit.sample(candidates, rng) - bandit_means)

        def order(values: np.ndarray) -> list[int]:
            return sorted(range(len(eligible)), key=lambda i: (-values[i], candidates[i][0]))

        exploit_top = set(order(scores)[:top_k])
        results: list[Recommendation] = []
        for rank, i in enumerate(order(scores + bonus)[:top_k], start=1):
            is_exploration = i not in exploit_top
            detail = {**components[i], "rule_score": float(rule_scores[i])}
            if past:
                detail["bandit_mean"] = float(bandit_means[i])
            if model_scores is not None:
                detail["model_prediction"] = float(model_scores[i])
            reasons, cautions = _explain(
                components[i],
                cfg.score_weights,
                plays=history.activity_count(eligible[i]),
                is_exploration=is_exploration,
            )
            results.append(
                Recommendation(
                    activity_id=eligible[i].activity_id,
                    name=eligible[i].name,
                    rank=rank,
                    score=float(scores[i]),
                    exploration_bonus=float(bonus[i]),
                    is_exploration=is_exploration,
                    components=detail,
                    reasons=reasons,
                    cautions=cautions,
                )
            )
        return RecommendationResult(tuple(results), excluded, strategy, len(past))

    def daily_plan(
        self, context: Context, *, explore: bool = True
    ) -> dict[RhythmSlot, RecommendationResult]:
        """Fill a generic rhythm: outdoor anchor, indoor game of the day, pre-bed instrument choice.

        ``context`` supplies the day's conditions. Illustrative slot times replace its clock time,
        and the pre-bed slot caps child energy and available minutes. No activity appears twice.
        """
        plan: dict[RhythmSlot, RecommendationResult] = {}
        used: set[str] = set()
        for item in _DAILY_RHYTHM:
            slot_context = replace(
                context,
                timestamp=datetime.combine(context.timestamp.date(), item.start),
                slot=item.slot,
                available_minutes=min(context.available_minutes, item.max_minutes),
                child_energy=min(context.child_energy, item.max_child_energy),
            )
            result = self.recommend(slot_context, top_k=item.options, explore=explore, exclude=used)
            used.update(rec.activity_id for rec in result.recommendations)
            plan[item.slot] = result
        return plan


def _timestamp_seed(when: datetime) -> int:
    return int((when - datetime(1, 1, 1)).total_seconds())


def _explain(
    components: Mapping[str, float],
    weights: ScoreWeights,
    *,
    plays: int,
    is_exploration: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Turn components into reasons and cautions, most influential first."""
    named = weights.as_dict()
    pull = {name: named[name] * (components[name] - 0.5) for name in named}
    if plays == 0:
        del pull["history"], pull["novelty"]
    ranked = sorted(pull, key=lambda name: -pull[name])
    reasons = [_POSITIVE[name] for name in ranked if pull[name] > 0][:3]
    cautions = [_NEGATIVE[name] for name in reversed(ranked) if pull[name] < 0][:2]
    if plays == 0:
        reasons.append("not tried yet")
    if is_exploration:
        reasons.insert(0, "suggested to learn more about what works")
    return tuple(reasons or ["best available option under the current constraints"]), tuple(
        cautions
    )
