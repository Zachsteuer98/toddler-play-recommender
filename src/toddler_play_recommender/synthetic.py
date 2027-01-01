"""Deterministic synthetic data for demos and tests. Nothing here describes a real child.

Outcomes come from an invented formula with noise. They exercise the pipeline and support no
conclusion about real children. ``random.Random`` keeps output identical across NumPy versions.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from .schema import Activity, Category, Context, PlayEvent, RhythmSlot, Weather
from .scoring import rule_violations

_OUT, _IN, _BED = (
    RhythmSlot.OUTDOOR_ANCHOR,
    RhythmSlot.INDOOR_GAME,
    RhythmSlot.PRE_BED_INSTRUMENT,
)
_C = Category

# id, name, category, energy, min age, max age, minutes, setup, mess, effort, supervision, slots
_CATALOGUE: tuple[
    tuple[str, str, Category, int, int, int, int, int, int, int, bool, tuple[RhythmSlot, ...]], ...
] = (
    ("park-climb", "Playground climbing", _C.GROSS_MOTOR, 5, 18, 60, 40, 10, 2, 3, True, (_OUT,)),
    ("puddle-walk", "Puddle walk", _C.NATURE, 4, 15, 60, 30, 8, 4, 3, False, (_OUT,)),
    ("leaf-hunt", "Leaf treasure hunt", _C.NATURE, 3, 15, 60, 25, 3, 2, 2, False, (_OUT,)),
    ("ball-kick", "Ball kicking", _C.GROSS_MOTOR, 5, 15, 60, 20, 2, 1, 3, False, (_OUT,)),
    ("bubble-chase", "Bubble chase", _C.GROSS_MOTOR, 4, 12, 60, 15, 2, 2, 2, False, (_OUT,)),
    ("sandbox-dig", "Sandbox digging", _C.SENSORY, 3, 18, 60, 35, 5, 4, 2, False, (_OUT,)),
    ("chalk-path", "Sidewalk chalk path", _C.ART, 3, 18, 60, 20, 3, 3, 2, False, (_OUT,)),
    ("nature-listen", "Listening walk", _C.NATURE, 2, 12, 60, 20, 2, 1, 1, False, (_OUT,)),
    ("block-tower", "Block towers", _C.FINE_MOTOR, 2, 12, 60, 20, 1, 1, 1, False, (_IN,)),
    ("cushion-course", "Cushion course", _C.GROSS_MOTOR, 5, 15, 60, 25, 8, 2, 4, True, (_IN,)),
    ("water-pour", "Water pouring tray", _C.SENSORY, 3, 15, 48, 25, 6, 5, 3, True, (_IN,)),
    ("sticker-scene", "Sticker scenes", _C.FINE_MOTOR, 1, 20, 60, 15, 1, 1, 1, False, (_IN,)),
    ("shape-puzzle", "Shape puzzles", _C.PUZZLE, 2, 15, 48, 15, 1, 1, 2, False, (_IN,)),
    ("play-kitchen", "Pretend kitchen", _C.PRETEND, 3, 18, 60, 30, 3, 2, 2, False, (_IN,)),
    ("finger-paint", "Finger painting", _C.ART, 3, 15, 60, 20, 10, 5, 4, True, (_IN,)),
    ("dance-freeze", "Freeze dance", _C.MUSIC, 5, 18, 60, 15, 1, 1, 3, False, (_IN,)),
    ("sock-match", "Sock matching", _C.PUZZLE, 2, 20, 60, 10, 1, 1, 1, False, (_IN,)),
    ("puppet-show", "Puppet show", _C.PRETEND, 2, 15, 60, 15, 3, 1, 3, False, (_IN,)),
    ("soft-shaker", "Soft egg shakers", _C.MUSIC, 2, 12, 60, 8, 0, 1, 1, False, (_BED, _IN)),
    ("xylophone", "Gentle xylophone", _C.MUSIC, 2, 15, 60, 10, 1, 1, 1, False, (_BED, _IN)),
    ("strum-along", "Quiet strum-along", _C.MUSIC, 1, 12, 60, 10, 1, 1, 2, False, (_BED,)),
    ("rain-stick", "Rain stick listening", _C.MUSIC, 1, 12, 60, 6, 0, 1, 1, False, (_BED,)),
    ("hand-drum", "Slow hand drum", _C.MUSIC, 2, 12, 60, 8, 0, 1, 1, False, (_BED,)),
    ("chime-bells", "Chime bells", _C.MUSIC, 1, 12, 60, 8, 1, 1, 1, False, (_BED,)),
)


def synthetic_activities() -> list[Activity]:
    """Return a small generic activity catalogue."""
    return [
        Activity(
            activity_id=activity_id,
            name=name,
            category=category,
            outdoor=_OUT in slots,
            energy=energy,
            min_age_months=min_age,
            max_age_months=max_age,
            typical_minutes=minutes,
            setup_minutes=setup,
            mess=mess,
            parent_effort=effort,
            close_supervision=supervision,
            slots=slots,
        )
        for (
            activity_id, name, category, energy, min_age, max_age,
            minutes, setup, mess, effort, supervision, slots,
        ) in _CATALOGUE
    ]  # fmt: skip


def _rating(value: float) -> int:
    return max(1, min(5, round(value)))


def synthetic_events(n_events: int = 600, seed: int = 7) -> list[PlayEvent]:
    """Simulate ``n_events`` sessions, three per day, for a fictional ``child-1``."""
    rng = random.Random(seed)
    activities = synthetic_activities()
    appeal = {activity.activity_id: rng.gauss(0, 0.8) for activity in activities}
    start = datetime(2025, 1, 1)
    slots = ((_OUT, 10), (_IN, 15), (_BED, 19))
    weathers = list(Weather)
    events: list[PlayEvent] = []
    for i in range(n_events):
        day, part = divmod(i, 3)
        slot, hour = slots[part]
        if part == 0:
            weather = rng.choices(weathers, weights=(35, 25, 15, 5, 8, 11, 1))[0]
            parent_energy = rng.randint(1, 5)
        context = Context(
            timestamp=start + timedelta(days=day, hours=hour, minutes=rng.randrange(0, 60, 5)),
            child_age_months=24 + day // 30,
            weather=weather,
            child_energy=rng.randint(1, 3) if slot is _BED else rng.randint(2, 5),
            parent_energy=parent_energy,
            available_minutes=rng.choice((10, 15, 20) if slot is _BED else (20, 30, 45, 60)),
            slot=slot,
        )
        eligible = [a for a in activities if not rule_violations(a, context)]
        if not eligible:  # Severe weather rules out the outdoor slot; play indoors instead.
            context = Context(
                timestamp=context.timestamp,
                child_age_months=context.child_age_months,
                weather=context.weather,
                child_energy=context.child_energy,
                parent_energy=context.parent_energy,
                available_minutes=context.available_minutes,
                slot=_IN,
            )
            eligible = [a for a in activities if not rule_violations(a, context)]
        activity = rng.choice(eligible)
        mismatch = abs(activity.energy - context.child_energy)
        strain = max(0, activity.parent_effort - context.parent_energy)
        damp = activity.outdoor and context.weather in {Weather.RAIN, Weather.COLD, Weather.HOT}
        joy = 4.1 + appeal[activity.activity_id] - 0.45 * mismatch - 0.6 * damp
        joy += rng.gauss(0, 0.6)
        limit = min(activity.typical_minutes, context.available_minutes)
        engaged = limit * min(1.2, max(0.1, joy / 4.5 + rng.gauss(0, 0.12)))
        stress = 1.2 + 0.6 * strain + 0.25 * (activity.mess - 1) + rng.gauss(0, 0.5)
        events.append(
            PlayEvent(
                event_id=f"syn-{i + 1:04d}",
                activity_id=activity.activity_id,
                context=context,
                enjoyment=_rating(joy),
                engagement_minutes=float(round(engaged)),
                repeat_requested=rng.random() < max(0.05, min(0.9, (joy - 2) / 3)),
                parent_stress=_rating(stress),
            )
        )
    return events
