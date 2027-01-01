from dataclasses import replace
from datetime import UTC, datetime

import pytest

from toddler_play_recommender.schema import (
    ACTIVITY_COLUMNS,
    EVENT_COLUMNS,
    Activity,
    PlayEvent,
    Recommendation,
    RhythmSlot,
    ValidationError,
)


def test_records_round_trip(activities, events):
    assert [Activity.from_dict(a.to_dict()) for a in activities] == activities
    assert [PlayEvent.from_dict(e.to_dict()) for e in events[:20]] == events[:20]
    assert tuple(activities[0].to_dict()) == ACTIVITY_COLUMNS
    assert tuple(events[0].to_dict()) == EVENT_COLUMNS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enjoyment", 0),
        ("enjoyment", 6),
        ("enjoyment", 4.5),
        ("parent_stress", True),
        ("engagement_minutes", -1),
        ("engagement_minutes", float("nan")),
        ("repeat_requested", "yes"),
        ("child_energy", 9),
        ("available_minutes", 0),
        ("child_key", "Not A Pseudonym"),
        ("timestamp", datetime(2025, 1, 1, tzinfo=UTC)),
    ],
)
def test_event_rejects_invalid_values(make_event, field, value):
    with pytest.raises(ValidationError, match=field):
        make_event(**{field: value})


def test_parsing_is_tolerant_but_never_guesses(events):
    row = events[0].to_dict()
    parsed = PlayEvent.from_dict({**row, "enjoyment": "4.0", "repeat_requested": "Yes"})
    assert parsed.enjoyment == 4 and parsed.repeat_requested is True
    for bad in ({"enjoyment": "4.5"}, {"repeat_requested": "maybe"}, {"weather": ""}):
        with pytest.raises(ValidationError, match=next(iter(bad))):
            PlayEvent.from_dict({**row, **bad})


def test_activity_cross_field_rules(activities):
    with pytest.raises(ValidationError, match="min_age_months"):
        replace(activities[0], min_age_months=50, max_age_months=20)
    with pytest.raises(ValidationError, match="any"):
        replace(activities[0], slots=(RhythmSlot.ANY,))


def test_recommendation_requires_a_reason():
    with pytest.raises(ValidationError, match="reason"):
        Recommendation("a", "A", 1, 0.5, 0.0, False, {}, ())
