"""Reproduce the synthetic-data results tables in README.md and docs/model-card.md.

Trains each model kind on synthetic logs from generator seeds 1-8 and prints
average holdout MAE against both baselines, plus how often the promotion gate
(lower MAE than both baselines on the holdout and the rolling backtest) passed.

Run after installing the package: ``python scripts/benchmark_synthetic.py``
"""

from toddler_play_recommender.models import train_model
from toddler_play_recommender.synthetic import synthetic_activities, synthetic_events

CONFIGS = (
    (120, "decision_tree", "Decision tree"),
    (270, "decision_tree", "Decision tree"),
    (270, "random_forest", "Random forest"),
    (270, "hist_gradient_boosting", "Gradient boosting"),
    (700, "random_forest", "Random forest"),
    (700, "hist_gradient_boosting", "Gradient boosting"),
)
SEEDS = range(1, 9)


def main() -> None:
    """Print the benchmark table as Markdown."""
    activities = synthetic_activities()
    print("| Events | Model | Model | Global average | Per-activity average | Promoted |")
    print("| --- | --- | --- | --- | --- | --- |")
    for n_events, kind, label in CONFIGS:
        maes: dict[str, list[float]] = {"model": [], "global": [], "activity": []}
        promoted = 0
        for seed in SEEDS:
            card = train_model(synthetic_events(n_events, seed=seed), activities, kind=kind).card
            maes["model"].append(float(card.holdout["model"]["mae"] or 0.0))
            maes["global"].append(float(card.holdout["baseline_global_mean"]["mae"] or 0.0))
            maes["activity"].append(float(card.holdout["baseline_activity_mean"]["mae"] or 0.0))
            promoted += card.promoted
        averages = {name: sum(values) / len(values) for name, values in maes.items()}
        print(
            f"| {n_events} | {label} | {averages['model']:.3f} | {averages['global']:.3f} "
            f"| {averages['activity']:.3f} | {promoted} of {len(list(SEEDS))} |"
        )


if __name__ == "__main__":
    main()
