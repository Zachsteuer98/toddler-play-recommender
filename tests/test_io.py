import pytest
from conftest import DATA

from toddler_play_recommender.io import (
    import_sheet_csv,
    load_activities,
    load_events,
    privacy_warnings,
    save_activities,
    save_events,
)
from toddler_play_recommender.schema import EVENT_COLUMNS, ValidationError

SHEET = (
    "Timestamp,Game,Child age (months),Weather,Child energy (1-5),Parent energy (1-5),"
    "Available minutes,Enjoyment (1-5),Engagement (minutes),Asked again?,Parent ease (1-5),Notes\n"
    "{date},Block Towers,24,clear,3,4,30,5,20,Yes,4,private text\n"
)


@pytest.mark.parametrize("suffix", ["csv", "json"])
def test_round_trip(activities, events, tmp_path, suffix):
    save_activities(activities, tmp_path / f"a.{suffix}")
    save_events(events[:10], tmp_path / f"e.{suffix}")
    assert load_activities(tmp_path / f"a.{suffix}") == activities
    assert load_events(tmp_path / f"e.{suffix}", activities) == events[:10]


def test_committed_samples_match_the_generator(activities, events):
    """Proves that the files in data/ are synthetic."""
    assert load_activities(DATA / "sample_activities.csv") == activities
    assert load_events(DATA / "sample_play_events.csv", activities) == events


def test_errors_list_every_bad_record(activities, events, tmp_path):
    path = tmp_path / "e.csv"
    save_events(events[:3], path)
    lines = path.read_text().splitlines()
    lines[1] = lines[1].replace("child-1", "")
    lines[3] = lines[3].replace("child-1", "")
    path.write_text("\n".join(lines))
    with pytest.raises(ValidationError, match=r"(?s)record 1: child_key.*record 3: child_key"):
        load_events(path, activities)


def test_duplicate_event_ids_are_rejected(activities, events, tmp_path):
    save_events([events[0], events[0]], tmp_path / "e.csv")
    with pytest.raises(ValidationError, match="duplicate event_id"):
        load_events(tmp_path / "e.csv", activities)


def test_sheet_import_maps_and_discards(activities, tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text(SHEET.format(date="3/4/2025 10:15:00"))
    events, dropped = import_sheet_csv(path, activities)
    assert dropped == ["Notes"]
    event = events[0]
    assert (event.event_id, event.activity_id) == ("sheet-00001", "block-tower")
    assert event.parent_stress == 2  # 6 - ease
    assert (event.context.timestamp.month, event.context.timestamp.day) == (3, 4)
    dmy, _ = import_sheet_csv(path, activities, date_order="dmy")
    assert (dmy[0].context.timestamp.month, dmy[0].context.timestamp.day) == (4, 3)


def test_sheet_import_rejects_problems(activities, tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text(SHEET.format(date="3/4/2025"))  # no time of day
    with pytest.raises(ValidationError, match="timestamp"):
        import_sheet_csv(path, activities)
    path.write_text(SHEET.format(date="2025-03-04 10:15").replace("Block Towers", "Mystery"))
    with pytest.raises(ValidationError, match="catalogue"):
        import_sheet_csv(path, activities)
    path.write_text("Game,Activity\na,b\n")
    with pytest.raises(ValidationError, match="more than one column"):
        import_sheet_csv(path, activities)


def test_privacy_scan_describes_without_echoing(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text("event_id,notes\ne1,write to someone@example.com\n")
    warnings = privacy_warnings(path, EVENT_COLUMNS)
    assert any("unexpected column" in w for w in warnings)
    assert any("e-mail" in w for w in warnings)
    assert "someone" not in " ".join(warnings)
