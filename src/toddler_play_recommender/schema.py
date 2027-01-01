"""Validated domain records. Standard library only.

The central modelling decision lives here: a :class:`PlayEvent` is *one play session*, not one
game. :class:`Context` holds only what is knowable **before** an activity is chosen; outcomes live
on the event. Keeping them apart is the first line of defence against target leakage.

There is deliberately no free-text notes field, because free text is where names and places leak.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar

_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_TRUE = frozenset({"true", "yes", "y", "1"})
_FALSE = frozenset({"false", "no", "n", "0"})


class ValidationError(ValueError):
    """Raised when a record violates the schema."""


class RhythmSlot(StrEnum):
    """Generic parts of a daily rhythm. These are roles, not clock times."""

    OUTDOOR_ANCHOR = "outdoor_anchor"
    INDOOR_GAME = "indoor_game"
    PRE_BED_INSTRUMENT = "pre_bed_instrument"
    ANY = "any"


class Weather(StrEnum):
    """Coarse conditions; never store a location or a precise reading."""

    CLEAR = "clear"
    CLOUDY = "cloudy"
    RAIN = "rain"
    SNOW = "snow"
    HOT = "hot"
    COLD = "cold"
    SEVERE = "severe"


class Category(StrEnum):
    """Activity families, used to share evidence between similar activities."""

    GROSS_MOTOR = "gross_motor"
    FINE_MOTOR = "fine_motor"
    SENSORY = "sensory"
    PRETEND = "pretend"
    PUZZLE = "puzzle"
    MUSIC = "music"
    NATURE = "nature"
    ART = "art"


def _check_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise ValidationError(
            f"{name} must be 1-64 lowercase letters, digits, '-' or '_', starting alphanumeric"
        )


def _check_int(name: str, value: int, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValidationError(f"{name} must be an integer from {low} to {high}, got {value!r}")


def _check_bool(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a bool, got {value!r}")


@dataclass(frozen=True, slots=True)
class Activity:
    """A catalogue entry. Every 1-5 scale runs from low to high."""

    activity_id: str
    name: str
    category: Category
    outdoor: bool
    energy: int
    min_age_months: int
    max_age_months: int
    typical_minutes: int
    setup_minutes: int
    mess: int
    parent_effort: int
    close_supervision: bool
    slots: tuple[RhythmSlot, ...]

    def __post_init__(self) -> None:
        _check_id("activity_id", self.activity_id)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("name must not be empty")
        if not isinstance(self.category, Category):
            raise ValidationError("category must be a Category")
        _check_bool("outdoor", self.outdoor)
        _check_bool("close_supervision", self.close_supervision)
        _check_int("energy", self.energy, 1, 5)
        _check_int("mess", self.mess, 1, 5)
        _check_int("parent_effort", self.parent_effort, 1, 5)
        _check_int("min_age_months", self.min_age_months, 0, 72)
        _check_int("max_age_months", self.max_age_months, 0, 72)
        if self.min_age_months > self.max_age_months:
            raise ValidationError("min_age_months must not exceed max_age_months")
        _check_int("typical_minutes", self.typical_minutes, 1, 240)
        _check_int("setup_minutes", self.setup_minutes, 0, 120)
        if not self.slots or not all(isinstance(slot, RhythmSlot) for slot in self.slots):
            raise ValidationError("slots must contain at least one RhythmSlot")
        if RhythmSlot.ANY in self.slots:
            raise ValidationError("'any' is a request filter; list concrete slots on activities")

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> Activity:
        """Parse a flat CSV/JSON record. ``slots`` is ``|``-separated or a list."""
        raw_slots = _require(row, "slots")
        parts = raw_slots.split("|") if isinstance(raw_slots, str) else list(raw_slots)
        return cls(
            activity_id=str(_require(row, "activity_id")).strip(),
            name=str(_require(row, "name")).strip(),
            category=parse_enum(Category, "category", _require(row, "category")),
            outdoor=parse_bool("outdoor", _require(row, "outdoor")),
            energy=parse_int("energy", _require(row, "energy")),
            min_age_months=parse_int("min_age_months", _require(row, "min_age_months")),
            max_age_months=parse_int("max_age_months", _require(row, "max_age_months")),
            typical_minutes=parse_int("typical_minutes", _require(row, "typical_minutes")),
            setup_minutes=parse_int("setup_minutes", _require(row, "setup_minutes")),
            mess=parse_int("mess", _require(row, "mess")),
            parent_effort=parse_int("parent_effort", _require(row, "parent_effort")),
            close_supervision=parse_bool("close_supervision", _require(row, "close_supervision")),
            slots=tuple(parse_enum(RhythmSlot, "slots", part) for part in parts),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a flat, JSON- and CSV-friendly record."""
        return {
            "activity_id": self.activity_id,
            "name": self.name,
            "category": self.category.value,
            "outdoor": self.outdoor,
            "energy": self.energy,
            "min_age_months": self.min_age_months,
            "max_age_months": self.max_age_months,
            "typical_minutes": self.typical_minutes,
            "setup_minutes": self.setup_minutes,
            "mess": self.mess,
            "parent_effort": self.parent_effort,
            "close_supervision": self.close_supervision,
            "slots": "|".join(slot.value for slot in self.slots),
        }


@dataclass(frozen=True, slots=True)
class Context:
    """What is known before choosing an activity.

    ``timestamp`` is naive local wall-clock time: "morning" is what matters, and a UTC offset would
    disclose a rough location. ``child_key`` is a pseudonym such as ``child-1``, never a name.
    """

    timestamp: datetime
    child_age_months: int
    weather: Weather
    child_energy: int
    parent_energy: int
    available_minutes: int
    slot: RhythmSlot = RhythmSlot.ANY
    child_key: str = "child-1"

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise ValidationError("timestamp must be a datetime")
        if self.timestamp.tzinfo is not None:
            raise ValidationError("timestamp must be local wall-clock time without a UTC offset")
        if not isinstance(self.weather, Weather):
            raise ValidationError("weather must be a Weather")
        if not isinstance(self.slot, RhythmSlot):
            raise ValidationError("slot must be a RhythmSlot")
        _check_id("child_key", self.child_key)
        _check_int("child_age_months", self.child_age_months, 0, 72)
        _check_int("child_energy", self.child_energy, 1, 5)
        _check_int("parent_energy", self.parent_energy, 1, 5)
        _check_int("available_minutes", self.available_minutes, 1, 480)


@dataclass(frozen=True, slots=True)
class PlayEvent:
    """One play session: the context, the activity chosen and what happened."""

    event_id: str
    activity_id: str
    context: Context
    enjoyment: int
    engagement_minutes: float
    repeat_requested: bool
    parent_stress: int

    def __post_init__(self) -> None:
        _check_id("event_id", self.event_id)
        _check_id("activity_id", self.activity_id)
        if not isinstance(self.context, Context):
            raise ValidationError("context must be a Context")
        _check_int("enjoyment", self.enjoyment, 1, 5)
        _check_int("parent_stress", self.parent_stress, 1, 5)
        _check_bool("repeat_requested", self.repeat_requested)
        minutes = self.engagement_minutes
        if (
            isinstance(minutes, bool)
            or not isinstance(minutes, (int, float))
            or not math.isfinite(minutes)
            or not 0 <= minutes <= 480
        ):
            raise ValidationError(f"engagement_minutes must be from 0 to 480, got {minutes!r}")

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> PlayEvent:
        """Parse a flat CSV/JSON record."""
        context = Context(
            timestamp=parse_timestamp(_require(row, "timestamp")),
            child_age_months=parse_int("child_age_months", _require(row, "child_age_months")),
            weather=parse_enum(Weather, "weather", _require(row, "weather")),
            child_energy=parse_int("child_energy", _require(row, "child_energy")),
            parent_energy=parse_int("parent_energy", _require(row, "parent_energy")),
            available_minutes=parse_int("available_minutes", _require(row, "available_minutes")),
            slot=parse_enum(RhythmSlot, "slot", _require(row, "slot")),
            child_key=str(_require(row, "child_key")).strip(),
        )
        return cls(
            event_id=str(_require(row, "event_id")).strip(),
            activity_id=str(_require(row, "activity_id")).strip(),
            context=context,
            enjoyment=parse_int("enjoyment", _require(row, "enjoyment")),
            engagement_minutes=parse_float(
                "engagement_minutes", _require(row, "engagement_minutes")
            ),
            repeat_requested=parse_bool("repeat_requested", _require(row, "repeat_requested")),
            parent_stress=parse_int("parent_stress", _require(row, "parent_stress")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a flat, JSON- and CSV-friendly record."""
        ctx = self.context
        return {
            "event_id": self.event_id,
            "timestamp": ctx.timestamp.isoformat(),
            "child_key": ctx.child_key,
            "child_age_months": ctx.child_age_months,
            "slot": ctx.slot.value,
            "weather": ctx.weather.value,
            "child_energy": ctx.child_energy,
            "parent_energy": ctx.parent_energy,
            "available_minutes": ctx.available_minutes,
            "activity_id": self.activity_id,
            "enjoyment": self.enjoyment,
            "engagement_minutes": self.engagement_minutes,
            "repeat_requested": self.repeat_requested,
            "parent_stress": self.parent_stress,
        }


@dataclass(frozen=True, slots=True)
class Recommendation:
    """One ranked suggestion with everything needed to explain it.

    ``score`` is the exploit estimate in [0, 1]. ``exploration_bonus`` is the signed Thompson
    perturbation added for ranking only, so exploration never disguises itself as confidence.
    """

    activity_id: str
    name: str
    rank: int
    score: float
    exploration_bonus: float
    is_exploration: bool
    components: Mapping[str, float]
    reasons: tuple[str, ...]
    cautions: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        _check_id("activity_id", self.activity_id)
        if self.rank < 1:
            raise ValidationError("rank must be at least 1")
        if not (math.isfinite(self.score) and math.isfinite(self.exploration_bonus)):
            raise ValidationError("score and exploration_bonus must be finite")
        if not self.reasons:
            raise ValidationError("a recommendation must carry at least one reason")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly record."""
        return {
            "activity_id": self.activity_id,
            "name": self.name,
            "rank": self.rank,
            "score": round(self.score, 4),
            "exploration_bonus": round(self.exploration_bonus, 4),
            "is_exploration": self.is_exploration,
            "components": {key: round(value, 4) for key, value in self.components.items()},
            "reasons": list(self.reasons),
            "cautions": list(self.cautions),
        }


ACTIVITY_COLUMNS: tuple[str, ...] = tuple(Activity.__dataclass_fields__)
EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "timestamp",
    "child_key",
    "child_age_months",
    "slot",
    "weather",
    "child_energy",
    "parent_energy",
    "available_minutes",
    "activity_id",
    "enjoyment",
    "engagement_minutes",
    "repeat_requested",
    "parent_stress",
)


def _require(row: Mapping[str, Any], name: str) -> Any:
    value = row.get(name)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValidationError(f"{name} is required")
    return value


def parse_float(name: str, value: Any) -> float:
    """Parse a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{name} must be a number") from None
    if not math.isfinite(number):
        raise ValidationError(f"{name} must be finite")
    return number


def parse_int(name: str, value: Any) -> int:
    """Parse an integer, accepting ``4.0`` (spreadsheets) but not ``4.5``."""
    number = parse_float(name, value)
    if not number.is_integer():
        raise ValidationError(f"{name} must be a whole number")
    return int(number)


def parse_bool(name: str, value: Any) -> bool:
    """Parse yes/no style values. Anything ambiguous is an error, never ``False``."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValidationError(f"{name} must be yes/no or true/false")


def parse_timestamp(value: Any) -> datetime:
    """Parse an ISO 8601 local timestamp."""
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).strip())
    except ValueError:
        raise ValidationError("timestamp must be ISO 8601, e.g. 2025-01-31T10:15:00") from None


EnumT = TypeVar("EnumT", bound=StrEnum)


def parse_enum(enum: type[EnumT], name: str, value: Any) -> EnumT:
    """Parse an enum value, tolerating case, spaces and hyphens."""
    text = re.sub(r"[\s-]+", "_", str(value).strip().lower())
    try:
        return enum(text)
    except ValueError:
        options = ", ".join(member.value for member in enum)
        raise ValidationError(f"{name} must be one of: {options}") from None
