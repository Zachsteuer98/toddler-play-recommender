"""Local CSV/JSON files and spreadsheet-export import. This module never touches the network.

Google Sheets import mapping
----------------------------
Download a sheet with *File > Download > CSV* and pass the file to :func:`import_sheet_csv`. Headers
are matched after lower-casing, dropping anything in parentheses and replacing punctuation with
``_``; "Enjoyment (1-5)" therefore becomes ``enjoyment``.

======================  =======================================================================
PlayEvent field         Accepted headers (after normalisation)
======================  =======================================================================
``timestamp``           timestamp, date, played_at
``activity_id``         activity, activity_id, game (an id or a catalogue name)
``child_age_months``    child_age_months, child_age, age_months
``slot``                slot, rhythm_slot (optional; defaults to ``any``)
``weather``             weather
``child_energy``        child_energy
``parent_energy``       parent_energy
``available_minutes``   available_minutes, time_available
``enjoyment``           enjoyment, enjoyment_rating
``engagement_minutes``  engagement_minutes, minutes_played, engagement
``repeat_requested``    repeat_requested, asked_again, repeat
``parent_stress``       parent_stress, stress
``parent_ease``         parent_ease, ease (converted: stress = 6 - ease; ignored if stress exists)
======================  =======================================================================

Every other column (names, e-mail addresses, notes, ...) is discarded, and its header is reported.
A games *matrix* with one row per game has no contexts or outcomes and cannot be imported as events.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from .history import check_events, index_activities
from .schema import (
    ACTIVITY_COLUMNS,
    EVENT_COLUMNS,
    Activity,
    PlayEvent,
    ValidationError,
    parse_int,
)

RecordT = TypeVar("RecordT")

SHEET_COLUMN_ALIASES: Mapping[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "date", "played_at"),
    "activity_id": ("activity", "activity_id", "game"),
    "child_age_months": ("child_age_months", "child_age", "age_months"),
    "slot": ("slot", "rhythm_slot"),
    "weather": ("weather",),
    "child_energy": ("child_energy",),
    "parent_energy": ("parent_energy",),
    "available_minutes": ("available_minutes", "time_available"),
    "enjoyment": ("enjoyment", "enjoyment_rating"),
    "engagement_minutes": ("engagement_minutes", "minutes_played", "engagement"),
    "repeat_requested": ("repeat_requested", "asked_again", "repeat"),
    "parent_stress": ("parent_stress", "stress"),
    "parent_ease": ("parent_ease", "ease"),
}

# Spreadsheet locales are ambiguous (3/4 may be March or April), so the order is explicit.
DATE_ORDERS: Mapping[str, tuple[str, ...]] = {
    "mdy": ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"),
    "dmy": ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"),
}

_EMAIL = re.compile(r"[^@\s,]+@[^@\s,]+\.[a-zA-Z]{2,}")
_URL = re.compile(r"https?://|docs\.google\.com", re.IGNORECASE)
_PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
_MAX_REPORTED_ERRORS = 10


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{path.name}: invalid JSON at line {exc.lineno}") from None
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValidationError(f"{path.name}: expected a JSON list of objects")
        return data
    if path.suffix.lower() != ".csv":
        raise ValidationError(f"{path.name}: expected a .csv or .json file")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise ValidationError(f"{path.name}: not a readable CSV table") from None
    return [{str(key): value for key, value in row.items()} for row in frame.to_dict("records")]


def _parse_rows(
    rows: Sequence[Mapping[str, Any]], parse: Callable[[Mapping[str, Any]], RecordT], source: str
) -> list[RecordT]:
    """Parse every row, reporting problems by row number so a file is fixed in one pass."""
    records: list[RecordT] = []
    errors: list[str] = []
    for number, row in enumerate(rows, start=1):
        try:
            records.append(parse(row))
        except ValidationError as exc:
            errors.append(f"record {number}: {exc}")
    if errors:
        shown = "\n  ".join(errors[:_MAX_REPORTED_ERRORS])
        extra = len(errors) - _MAX_REPORTED_ERRORS
        more = f"\n  ... and {extra} more" if extra > 0 else ""
        raise ValidationError(f"{source}: {len(errors)} invalid record(s)\n  {shown}{more}")
    return records


def load_activities(path: str | Path) -> list[Activity]:
    """Load and validate a catalogue from CSV or JSON."""
    source = Path(path)
    activities = _parse_rows(_read_rows(source), Activity.from_dict, source.name)
    index_activities(activities)
    return activities


def load_events(path: str | Path, activities: Sequence[Activity]) -> list[PlayEvent]:
    """Load and validate events from CSV or JSON, checking activity references."""
    source = Path(path)
    events = _parse_rows(_read_rows(source), PlayEvent.from_dict, source.name)
    check_events(events, index_activities(activities))
    return events


def _write_rows(rows: list[dict[str, Any]], columns: Sequence[str], path: str | Path) -> None:
    target = Path(path)
    if target.suffix.lower() not in {".csv", ".json"}:
        raise ValidationError(f"{target.name}: expected a .csv or .json file")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    else:
        frame = pd.DataFrame(rows, columns=list(columns))
        frame.to_csv(target, index=False, lineterminator="\n")


def save_activities(activities: Sequence[Activity], path: str | Path) -> None:
    """Save a catalogue as CSV or JSON, by file extension."""
    _write_rows([activity.to_dict() for activity in activities], ACTIVITY_COLUMNS, path)


def save_events(events: Sequence[PlayEvent], path: str | Path) -> None:
    """Save events as CSV or JSON, by file extension."""
    _write_rows([event.to_dict() for event in events], EVENT_COLUMNS, path)


def _normalise(text: str) -> str:
    without_units = re.sub(r"\([^)]*\)", "", text.lower())
    return re.sub(r"[^a-z0-9]+", "_", without_units).strip("_")


def _parse_sheet_timestamp(text: str, date_order: str) -> datetime:
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for pattern in DATE_ORDERS[date_order]:
        try:
            return datetime.strptime(text, pattern)
        except ValueError:
            continue
    raise ValidationError(f"timestamp must be ISO 8601 or a {date_order} date with a time")


def import_sheet_csv(
    path: str | Path,
    activities: Sequence[Activity],
    *,
    child_key: str = "child-1",
    date_order: str = "mdy",
) -> tuple[list[PlayEvent], list[str]]:
    """Convert a spreadsheet CSV export to events.

    Returns the events and the headers that were discarded. Event ids are derived from row position,
    so re-importing a sheet that only had rows appended keeps existing ids stable.
    """
    if date_order not in DATE_ORDERS:
        raise ValidationError(f"date_order must be one of: {', '.join(DATE_ORDERS)}")
    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise ValidationError(f"{source.name}: expected a .csv export")
    rows = _read_rows(source)
    field_for = {alias: name for name, aliases in SHEET_COLUMN_ALIASES.items() for alias in aliases}
    mapping: dict[str, str] = {}
    dropped: list[str] = []
    for header in rows[0] if rows else ():
        name = field_for.get(_normalise(header))
        if name is None:
            dropped.append(header)
        elif name in mapping.values():
            raise ValidationError(f"{source.name}: more than one column maps to {name}")
        else:
            mapping[header] = name

    names = {_normalise(activity.name): activity.activity_id for activity in activities}
    names.update(
        {_normalise(activity.activity_id): activity.activity_id for activity in activities}
    )
    numbered = [{**row, "\0row": number} for number, row in enumerate(rows, start=1)]

    def parse(row: Mapping[str, Any]) -> PlayEvent:
        record: dict[str, Any] = {name: row[header].strip() for header, name in mapping.items()}
        ease = record.pop("parent_ease", "")
        if not record.get("parent_stress") and ease:
            record["parent_stress"] = 6 - parse_int("parent_ease", ease)
        activity_id = names.get(_normalise(record.get("activity_id", "")))
        if activity_id is None:
            raise ValidationError("activity is missing or not in the catalogue")
        record["activity_id"] = activity_id
        if record.get("timestamp"):
            record["timestamp"] = _parse_sheet_timestamp(record["timestamp"], date_order)
        record["slot"] = record.get("slot") or "any"
        record["child_key"] = child_key
        record["event_id"] = f"sheet-{row[chr(0) + 'row']:05d}"
        return PlayEvent.from_dict(record)

    return _parse_rows(numbered, parse, source.name), dropped


def privacy_warnings(path: str | Path, allowed_columns: Sequence[str]) -> list[str]:
    """Heuristically flag content that does not belong in a data file.

    Finds unexpected columns and values resembling e-mail addresses, URLs or phone numbers. Matches
    are described but never echoed. This cannot recognise names, so it does not replace review.
    """
    warnings: set[str] = set()
    patterns = (("an e-mail address", _EMAIL), ("a URL", _URL), ("a phone number", _PHONE))
    for number, row in enumerate(_read_rows(Path(path)), start=1):
        for column, value in row.items():
            if column not in allowed_columns:
                warnings.add(f"unexpected column: {column!r}")
            if column == "timestamp":
                continue
            for label, pattern in patterns:
                if pattern.search(str(value)):
                    warnings.add(f"record {number}, column {column!r}: looks like {label}")
    return sorted(warnings)
