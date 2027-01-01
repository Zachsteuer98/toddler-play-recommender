"""Regenerate the synthetic files in ``data/``. Never replace them with real records."""

from pathlib import Path

from toddler_play_recommender.io import save_activities, save_events
from toddler_play_recommender.synthetic import synthetic_activities, synthetic_events

if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    save_activities(synthetic_activities(), data / "sample_activities.csv")
    save_events(synthetic_events(), data / "sample_play_events.csv")
    print(f"Wrote synthetic sample data to {data}")
