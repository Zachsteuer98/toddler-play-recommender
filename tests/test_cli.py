import json
import subprocess
import sys

import pytest
from conftest import DATA

from toddler_play_recommender.cli import main
from toddler_play_recommender.io import save_events

ACTIVITIES = ["--activities", str(DATA / "sample_activities.csv")]
EVENTS = ["--events", str(DATA / "sample_play_events.csv")]
CONTEXT = ["--age-months", "30", "--timestamp", "2025-07-21T10:00:00"]


def test_module_entry_point():
    command = [sys.executable, "-m", "toddler_play_recommender", "--version"]
    assert subprocess.run(command, capture_output=True, check=True).stdout


def test_demo(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "synthetic" in out and "pre_bed_instrument" in out and "promoted: yes" in out


def test_train_then_recommend(activities, events, tmp_path, capsys):
    log, model = tmp_path / "events.csv", tmp_path / "model.joblib"
    save_events(events[:80], log)
    args = ["--events", str(log), "--model-out", str(model), "--show-rules"]
    assert main(["train", *ACTIVITIES, *args]) == 0
    assert "|---" in capsys.readouterr().out
    assert model.with_suffix(".card.json").exists()
    args = [*ACTIVITIES, "--events", str(log), "--model", str(model), *CONTEXT, "--json"]
    assert main(["recommend", *args]) == 0
    assert len(json.loads(capsys.readouterr().out)["recommendations"]) == 3


def test_cold_start_and_plan(capsys):
    assert main(["recommend", *ACTIVITIES, *CONTEXT, "--no-explore"]) == 0
    assert "strategy: rules (0 events)" in capsys.readouterr().out
    assert main(["recommend", *ACTIVITIES, *EVENTS, *CONTEXT, "--plan", "--json"]) == 0
    assert list(json.loads(capsys.readouterr().out)) == [
        "outdoor_anchor",
        "indoor_game",
        "pre_bed_instrument",
    ]


def test_validate(tmp_path, capsys):
    assert main(["validate", *ACTIVITIES, *EVENTS]) == 0
    leaky = tmp_path / "events.csv"
    lines = (DATA / "sample_play_events.csv").read_text().splitlines()[:2]
    leaky.write_text(f"{lines[0]},notes\n{lines[1]},someone@example.com\n")
    assert main(["validate", *ACTIVITIES, "--events", str(leaky)]) == 1
    assert "privacy" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["validate", "--activities", "missing.csv"],
        ["recommend", *ACTIVITIES, "--age-months", "999"],
    ],
)
def test_user_errors_exit_cleanly(args, capsys):
    assert main(args) == 2
    assert capsys.readouterr().err.startswith("error:")
