"""Supervised models, temporal validation, model cards and persistence.

Model capacity follows the amount of data (see :func:`select_model_kind`). Validation always trains
on the past and tests on the future. A model is *promoted* only if it beats the best simple baseline
on both the final holdout and the rolling backtest; the recommender ignores unpromoted models.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor, export_text

from .features import training_frame
from .history import check_events, index_activities, shrunk_mean
from .reward import DEFAULT_REWARD_WEIGHTS, RewardWeights, compute_reward
from .schema import Activity, PlayEvent, ValidationError

FloatArray = NDArray[np.float64]

MIN_TRAIN_EVENTS = 50
FOREST_MIN_EVENTS = 200
BOOSTING_MIN_EVENTS = 500
MODEL_KINDS = ("decision_tree", "random_forest", "hist_gradient_boosting")
TARGETS = ("reward", "enjoyment", "engagement_minutes", "repeat_requested", "parent_stress")
_FORMAT_VERSION = 1


class InsufficientDataError(ValueError):
    """Raised when there are too few events to train responsibly."""


@dataclass(frozen=True, slots=True)
class ModelCard:
    """Aggregate training facts. Holds no dates, ids or individual rows."""

    kind: str
    target: str
    n_events: int
    n_train: int
    n_test: int
    seed: int
    holdout: Mapping[str, Mapping[str, float | None]]
    backtest_mae: Mapping[str, float]
    promoted: bool
    top_features: Mapping[str, float]
    sklearn_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly record."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """A fitted estimator with the metadata needed to use it safely."""

    estimator: Any
    feature_names: tuple[str, ...]
    reward_weights: RewardWeights
    card: ModelCard

    def predict(self, frame: pd.DataFrame) -> FloatArray:
        """Predict the target for feature rows."""
        missing = set(self.feature_names) - set(frame.columns)
        if missing:
            raise ValidationError(f"missing features: {sorted(missing)}")
        return np.asarray(self.estimator.predict(frame[list(self.feature_names)]), dtype=float)

    def rules_text(self) -> str | None:
        """Return readable if/else rules for a decision tree, otherwise ``None``."""
        if not isinstance(self.estimator, DecisionTreeRegressor):
            return None
        return str(export_text(self.estimator, feature_names=list(self.feature_names)))


def select_model_kind(n_events: int) -> str | None:
    """Choose model capacity from data volume; ``None`` means stay with rules."""
    if n_events < MIN_TRAIN_EVENTS:
        return None
    if n_events < FOREST_MIN_EVENTS:
        return "decision_tree"
    if n_events < BOOSTING_MIN_EVENTS:
        return "random_forest"
    return "hist_gradient_boosting"


def _make_estimator(kind: str, n_rows: int, seed: int) -> Any:
    if kind == "decision_tree":
        depth = 3 if n_rows < 100 else 4 if n_rows < 150 else 5
        return DecisionTreeRegressor(
            max_depth=depth, min_samples_leaf=max(5, n_rows // 20), random_state=seed
        )
    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.5, random_state=seed
        )
    if kind == "hist_gradient_boosting":
        # Early stopping would carve out a *random* validation split, so it is disabled.
        return HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
    raise ValidationError(f"kind must be 'auto' or one of: {', '.join(MODEL_KINDS)}")


def temporal_cut(events: Sequence[PlayEvent], position: int) -> int:
    """Move a split point earlier until it does not divide events sharing a timestamp.

    ``events`` must be in chronological order.
    """
    while (
        0 < position < len(events)
        and events[position - 1].context.timestamp == events[position].context.timestamp
    ):
        position -= 1
    return position


def _target_values(
    events: Sequence[PlayEvent],
    catalogue: Mapping[str, Activity],
    target: str,
    weights: RewardWeights,
) -> FloatArray:
    if target not in TARGETS:
        raise ValidationError(f"target must be one of: {', '.join(TARGETS)}")
    if target == "reward":
        values = [compute_reward(e, catalogue[e.activity_id], weights) for e in events]
    else:
        values = [float(getattr(e, target)) for e in events]
    return np.array(values, dtype=float)


def _running_activity_means(events: Sequence[PlayEvent], y: FloatArray, start: int) -> FloatArray:
    """Predict rows from ``start`` on as the shrunk mean of the same child's earlier sessions.

    This baseline keeps learning during the test period, exactly as the history features do.
    A frozen baseline would flatter the model.
    """
    prior = float(y[:start].mean())
    stats: dict[tuple[str, str], tuple[int, float]] = {}
    predictions: list[float] = []
    observed = 0
    for i, event in enumerate(events):
        while events[observed].context.timestamp < event.context.timestamp:
            past = events[observed]
            key = (past.context.child_key, past.activity_id)
            count, total = stats.get(key, (0, 0.0))
            stats[key] = (count + 1, total + float(y[observed]))
            observed += 1
        if i >= start:
            count, total = stats.get((event.context.child_key, event.activity_id), (0, 0.0))
            predictions.append(shrunk_mean(total, count, prior))
    return np.array(predictions)


def regression_metrics(actual: FloatArray, predicted: FloatArray) -> dict[str, float | None]:
    """Return MAE, RMSE and Spearman rank correlation (``None`` when undefined)."""
    error = actual - predicted
    spearman: float | None = None
    if np.ptp(actual) > 1e-12 and np.ptp(predicted) > 1e-12:
        ranks = (pd.Series(actual).rank().to_numpy(), pd.Series(predicted).rank().to_numpy())
        spearman = float(np.corrcoef(*ranks)[0, 1])
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": math.sqrt(float((error**2).mean())),
        "spearman": spearman,
    }


def _evaluate_window(
    kind: str,
    x: pd.DataFrame,
    y: FloatArray,
    events: Sequence[PlayEvent],
    start: int,
    stop: int,
    seed: int,
) -> tuple[Any, dict[str, dict[str, float | None]]]:
    """Fit on rows before ``start`` and evaluate on ``[start, stop)``."""
    estimator = _make_estimator(kind, start, seed).fit(x.iloc[:start], y[:start])
    actual = y[start:stop]
    predictions = {
        "model": np.asarray(estimator.predict(x.iloc[start:stop]), dtype=float),
        "baseline_global_mean": np.full(stop - start, y[:start].mean()),
        "baseline_activity_mean": _running_activity_means(events[:stop], y[:stop], start),
    }
    return estimator, {
        name: regression_metrics(actual, predicted) for name, predicted in predictions.items()
    }


def _beats_baselines(mae: Mapping[str, float]) -> bool:
    return mae["model"] < min(value for name, value in mae.items() if name != "model")


def train_model(
    events: Sequence[PlayEvent],
    activities: Sequence[Activity],
    *,
    kind: str = "auto",
    target: str = "reward",
    test_fraction: float = 0.2,
    backtest_folds: int = 3,
    seed: int = 42,
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> TrainedModel:
    """Validate on the future, then refit on all events for use.

    The final ``test_fraction`` of the timeline is the holdout. The backtest uses expanding windows
    over the earlier part only, so the two checks score different events.
    """
    if not 0.1 <= test_fraction <= 0.5:
        raise ValidationError("test_fraction must be from 0.1 to 0.5")
    if backtest_folds < 1:
        raise ValidationError("backtest_folds must be at least 1")
    if len(events) < MIN_TRAIN_EVENTS:
        raise InsufficientDataError(
            f"need at least {MIN_TRAIN_EVENTS} events to train, got {len(events)}; "
            "the rules-based recommender works without a model"
        )
    catalogue = index_activities(activities)
    check_events(events, catalogue)
    resolved = str(select_model_kind(len(events))) if kind == "auto" else kind

    x, ordered = training_frame(events, catalogue, weights)
    y = _target_values(ordered, catalogue, target, weights)
    n = len(ordered)
    split = temporal_cut(ordered, round(n * (1 - test_fraction)))
    if split < 20:
        raise InsufficientDataError("too few distinct timestamps for a temporal split")
    fitted, holdout = _evaluate_window(resolved, x, y, ordered, split, n, seed)

    # Expanding windows over the second half of the pre-holdout timeline.
    edges = [
        temporal_cut(ordered, int(edge))
        for edge in np.linspace(split / 2, split, backtest_folds + 1)
    ]
    folds = [
        _evaluate_window(resolved, x, y, ordered, start, stop, seed)[1]
        for start, stop in pairwise(edges)
        if 0 < start < stop
    ]
    if not folds:
        raise InsufficientDataError("too few distinct timestamps for a rolling backtest")
    backtest = {
        name: float(np.mean([float(fold[name]["mae"] or 0.0) for fold in folds]))
        for name in holdout
    }

    importance = permutation_importance(
        fitted,
        x.iloc[split:],
        y[split:],
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=seed,
    ).importances_mean
    ranked = sorted(zip(x.columns, importance, strict=True), key=lambda item: -item[1])[:8]
    card = ModelCard(
        kind=resolved,
        target=target,
        n_events=n,
        n_train=split,
        n_test=n - split,
        seed=seed,
        holdout=holdout,
        backtest_mae=backtest,
        promoted=_beats_baselines({k: float(v["mae"] or 0.0) for k, v in holdout.items()})
        and _beats_baselines(backtest),
        top_features={str(name): float(value) for name, value in ranked if value > 0},
        sklearn_version=sklearn.__version__,
    )
    final = _make_estimator(resolved, n, seed).fit(x, y)
    return TrainedModel(final, tuple(str(c) for c in x.columns), weights, card)


def save_model(model: TrainedModel, path: str | Path) -> Path:
    """Save a model plus a JSON model card beside it; return the card path."""
    target = Path(path)
    card_path = target.with_suffix(".card.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": _FORMAT_VERSION,
            "estimator": model.estimator,
            "feature_names": list(model.feature_names),
            "reward_weights": asdict(model.reward_weights),
            "card": model.card.to_dict(),
        },
        target,
    )
    card_path.write_text(json.dumps(model.card.to_dict(), indent=2) + "\n", encoding="utf-8")
    return card_path


def load_model(path: str | Path) -> TrainedModel:
    """Load a model saved by :func:`save_model`.

    Warning: joblib files are pickles and can execute code. Only load files you created yourself.
    """
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict) or payload.get("format_version") != _FORMAT_VERSION:
        raise ValidationError("unsupported model file; retrain with this version")
    card = ModelCard(**payload["card"])
    if card.sklearn_version != sklearn.__version__:
        raise ValidationError(
            f"model was trained with scikit-learn {card.sklearn_version}, "
            f"but {sklearn.__version__} is installed; retrain it"
        )
    return TrainedModel(
        estimator=payload["estimator"],
        feature_names=tuple(payload["feature_names"]),
        reward_weights=RewardWeights(**payload["reward_weights"]),
        card=card,
    )
