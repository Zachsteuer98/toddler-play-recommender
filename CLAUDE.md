# Instructions for Claude, Hobo and other agents

Explainable toddler play recommendations from event-level logs. Start with
`docs/architecture.md`.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
pytest                               # all tests
pytest tests/test_bandit.py          # one area
ruff check . && ruff format --check . && mypy
toddler-play demo                    # end to end on synthetic data
toddler-play validate --activities data/sample_activities.csv --events data/sample_play_events.csv
python scripts/generate_sample_data.py   # after changing synthetic.py
```

Run the tests, lint, format check and mypy before calling work finished. Report failures as they are.

## Privacy rules (non-negotiable)

- This repo is public. Never add real child or family data: names, birthdays, schedules, locations,
  e-mail addresses, sheet IDs or URLs, photos, or records "anonymised" from real ones.
- That includes tests, docs, commit messages, issues and screenshots.
- `data/` holds only generator output. `test_committed_samples_match_the_generator` enforces this;
  never edit those files by hand or weaken the test.
- Never commit trained models or model cards.
- Do not add free-text, name or location fields to the schema.
- No network calls in library code. No credentials anywhere.
- If you find real data in the repo, stop and tell the maintainer. Deleting it in a new commit does
  not remove it from history.

## Modelling guardrails

- One row is one play event, never one game.
- `Context` holds only what is known before the choice. Outcomes belong on `PlayEvent`.
- Get history only from `history.replay` or a `HistoryState` built from strictly earlier events.
- Never use a random train/test split, shuffled cross-validation or random early stopping.
- Keep both baselines and the promotion gate. Do not tune until a model happens to pass.
- `reward.compute_reward` is the only reward definition.
- Hard rules in `scoring.rule_violations` always apply. Models and exploration cannot bypass them.
- Every recommendation needs a reason, and exploration must be labelled as such.
- Pass seeds explicitly; never use global random state.
- No neural networks until the conditions in `docs/roadmap.md` are met.

## Module map

| Module | Owns |
| --- | --- |
| `schema.py` | Records, validation, parsing |
| `reward.py` | The reward |
| `history.py` | Point-in-time state and replay |
| `scoring.py` | Hard rules and weighted score |
| `features.py` | Model features |
| `models.py` | Training, temporal validation, model cards, persistence |
| `bandit.py` | Linear Thompson sampling |
| `recommend.py` | Blending, exploration, explanations, daily plan |
| `io.py` | CSV/JSON, spreadsheet import, privacy scan |
| `synthetic.py` | Fictional catalogue and event generator |
| `cli.py` | Command line |

Imports point down this list's dependency order: `schema` <- `reward` <- `history` <- `scoring` <-
`features`/`bandit` <- `models` <- `recommend` <- `cli`. Avoid cycles.

## Conventions

- Python 3.11+, full type hints, strict mypy, 100-character lines.
- Runtime dependencies are numpy, pandas, scikit-learn and joblib. Discuss before adding one.
- When behaviour changes, update the matching file in `docs/`.
- Commit or push only when asked.
