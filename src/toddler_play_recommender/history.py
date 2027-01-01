"""Point-in-time history: what was known just before each decision.

Every history-dependent value in the package comes from :class:`HistoryState`, and every
training-time replay goes through :func:`replay`. That gives "no future leakage" one implementation
to review and test.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from itertools import groupby

from .reward import DEFAULT_REWARD_WEIGHTS, RewardWeights, compute_reward
from .schema import Activity, Category, PlayEvent, ValidationError

PRIOR_MEAN = 0.5
PRIOR_STRENGTH = 4.0


def shrunk_mean(total: float, count: int, prior: float, strength: float = PRIOR_STRENGTH) -> float:
    """Average pulled towards ``prior`` as if ``strength`` prior observations existed."""
    return (total + strength * prior) / (count + strength)


class HistoryState:
    """Running reward statistics for one child.

    Means are shrunk hierarchically (activity -> category -> child -> neutral prior), so one great
    session does not make an activity look perfect.
    """

    def __init__(self, weights: RewardWeights = DEFAULT_REWARD_WEIGHTS) -> None:
        self._weights = weights
        self._count = 0
        self._total = 0.0
        self._activity: dict[str, tuple[int, float]] = {}
        self._category: dict[Category, tuple[int, float]] = {}
        self._last_played: dict[str, datetime] = {}

    @property
    def count(self) -> int:
        """Number of observed events."""
        return self._count

    def observe(self, event: PlayEvent, activity: Activity) -> None:
        """Add one completed event."""
        reward = compute_reward(event, activity, self._weights)
        self._count += 1
        self._total += reward
        count, total = self._activity.get(activity.activity_id, (0, 0.0))
        self._activity[activity.activity_id] = (count + 1, total + reward)
        count, total = self._category.get(activity.category, (0, 0.0))
        self._category[activity.category] = (count + 1, total + reward)
        previous = self._last_played.get(activity.activity_id)
        when = event.context.timestamp
        self._last_played[activity.activity_id] = when if previous is None else max(previous, when)

    def activity_count(self, activity: Activity) -> int:
        """Times this activity has been played."""
        return self._activity.get(activity.activity_id, (0, 0.0))[0]

    def category_mean(self, activity: Activity) -> float:
        """Shrunk mean reward of the activity's category."""
        overall = shrunk_mean(self._total, self._count, PRIOR_MEAN)
        count, total = self._category.get(activity.category, (0, 0.0))
        return shrunk_mean(total, count, overall)

    def activity_mean(self, activity: Activity) -> float:
        """Shrunk mean reward of the activity."""
        count, total = self._activity.get(activity.activity_id, (0, 0.0))
        return shrunk_mean(total, count, self.category_mean(activity))

    def days_since(self, activity: Activity, when: datetime) -> float | None:
        """Days since the activity was last played, or ``None`` if never."""
        last = self._last_played.get(activity.activity_id)
        return None if last is None else max(0.0, (when - last).total_seconds() / 86_400)


def index_activities(activities: Iterable[Activity]) -> dict[str, Activity]:
    """Index a catalogue by id, rejecting duplicates."""
    index: dict[str, Activity] = {}
    for activity in activities:
        if activity.activity_id in index:
            raise ValidationError(f"duplicate activity_id: {activity.activity_id}")
        index[activity.activity_id] = activity
    return index


def check_events(events: Iterable[PlayEvent], catalogue: Mapping[str, Activity]) -> None:
    """Reject duplicate event ids and references to unknown activities."""
    seen: set[str] = set()
    for event in events:
        if event.event_id in seen:
            raise ValidationError(f"duplicate event_id: {event.event_id}")
        seen.add(event.event_id)
        if event.activity_id not in catalogue:
            raise ValidationError(
                f"event {event.event_id} references unknown activity_id: {event.activity_id}"
            )


def sort_events(events: Iterable[PlayEvent]) -> list[PlayEvent]:
    """Sort chronologically with a stable tie-break."""
    return sorted(events, key=lambda event: (event.context.timestamp, event.event_id))


def replay(
    events: Sequence[PlayEvent],
    catalogue: Mapping[str, Activity],
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> Iterator[tuple[PlayEvent, Activity, HistoryState]]:
    """Yield each event with that child's history from *strictly earlier* timestamps.

    Events sharing a timestamp never see each other. The yielded state is live and mutates as
    iteration proceeds, so read from it immediately rather than keeping it.
    """
    states: defaultdict[str, HistoryState] = defaultdict(lambda: HistoryState(weights))
    for _, group in groupby(sort_events(events), key=lambda event: event.context.timestamp):
        batch = list(group)
        for event in batch:
            yield event, catalogue[event.activity_id], states[event.context.child_key]
        for event in batch:
            states[event.context.child_key].observe(event, catalogue[event.activity_id])
