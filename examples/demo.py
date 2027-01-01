"""Use the library directly on the synthetic sample files.

Run from anywhere after installing the package: ``python examples/demo.py``
"""

from datetime import datetime
from pathlib import Path

from toddler_play_recommender import Context, Recommender, Weather
from toddler_play_recommender.io import load_activities, load_events
from toddler_play_recommender.models import train_model

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    """Train on the sample log, then recommend for one context."""
    activities = load_activities(DATA / "sample_activities.csv")
    events = load_events(DATA / "sample_play_events.csv", activities)
    model = train_model(events, activities)
    print(f"{model.card.kind}: promoted={model.card.promoted}")

    context = Context(
        timestamp=datetime(2025, 7, 21, 15),
        child_age_months=30,
        weather=Weather.RAIN,
        child_energy=3,
        parent_energy=2,
        available_minutes=30,
    )
    result = Recommender(activities, events, model=model).recommend(context)
    for rec in result.recommendations:
        print(f"{rec.rank}. {rec.name} ({rec.score:.2f}): {'; '.join(rec.reasons)}")


if __name__ == "__main__":
    main()
