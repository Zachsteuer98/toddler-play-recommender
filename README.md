# toddler-play-recommender

Suggests what to play next with a toddler, explains why, and learns from what actually happened.
It runs locally and makes no network calls.

## The problem

A list of games with ratings can't answer the useful question: *what is likely to go well right
now?* The same game can delight a rested child on a dry morning and fall apart before bed. So this
project records **one row per play event, not one row per game**. Each row holds the context before
the choice, the activity chosen, and the outcome.

It tries to maximise a single reward:

```text
reward = enjoyment + engagement + repeat request - parent stress     (weighted, scaled to 0-1)
```

Parent stress counts because an activity that wears out the parent won't be repeated, however fun.

## Architecture

```mermaid
flowchart LR
    CSV[CSV / JSON log] --> Schema[Schema validation]
    Sheet[Spreadsheet CSV export] --> Import[Column mapping<br/>drops everything else] --> Schema
    Schema --> Replay[Point-in-time replay]
    Replay --> Train[Train and validate<br/>on later events]
    Train --> Gate{Beats the<br/>baselines?}
    Context[Current context] --> Rules[Hard rules]
    Rules --> Score[Weighted score]
    Replay --> Score
    Replay --> Bandit[Thompson sampling<br/>bandit]
    Score --> Blend[Blend]
    Bandit --> Blend
    Gate -- yes --> Blend
    Gate -- no --> Ignored[Model ignored]
    Blend --> Out[Ranked suggestions<br/>with reasons]
```

Hard rules run first, and neither a model nor exploration can override them. See
[docs/architecture.md](docs/architecture.md).

## Quickstart

Requires Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

toddler-play demo
```

With files (the samples are synthetic):

```bash
toddler-play validate --activities data/sample_activities.csv --events data/sample_play_events.csv

toddler-play train --activities data/sample_activities.csv --events data/sample_play_events.csv

toddler-play recommend \
  --activities data/sample_activities.csv --events data/sample_play_events.csv \
  --model artifacts/model.joblib \
  --age-months 30 --weather rain --child-energy 4 --parent-energy 2 --minutes 30
```

Add `--plan` for a daily rhythm, `--no-explore` to rank by score only, or `--json` for structured
output. Omit `--events` and `--model` for a cold start. To convert a spreadsheet export, use
`toddler-play import-sheet`; the accepted columns are in [docs/data-model.md](docs/data-model.md).

From Python:

```python
from datetime import datetime
from toddler_play_recommender import Context, Recommender, Weather
from toddler_play_recommender.io import load_activities

recommender = Recommender(load_activities("data/sample_activities.csv"))
context = Context(
    timestamp=datetime(2025, 7, 21, 10),
    child_age_months=30,
    weather=Weather.CLOUDY,
    child_energy=4,
    parent_energy=3,
    available_minutes=45,
)
for rec in recommender.recommend(context).recommendations:
    print(rec.name, rec.reasons)
```

### Daily rhythm

`--plan` fills three generic slots: an **outdoor anchor**, an **indoor game of the day** and a
**pre-bed instrument choice** with two calm options for the child to pick from. The slots are roles,
not a schedule to follow.

## Model progression

| Events | Approach | Why |
| --- | --- | --- |
| 0-49 | Rules and weighted score | Too little data to validate a model |
| 50-199 | Decision tree, depth 3-5 | Can be read and questioned |
| 200-499 | Random forest | Captures interactions, tolerates noise |
| 500+ | Histogram gradient boosting | More capacity once data supports it |
| Every stage | Contextual bandit | Balances trying new things with known favourites |
| Later | Neural network with embeddings | Only with 500-1000+ events *and* evidence that it helps, ideally from many families |

A neural network is not the starting point: one family's log is small, tabular and noisy, so a
network would mostly memorise it, and its suggestions would be harder to explain. Embeddings become
useful when many children share activities.

The event counts only decide which model is *tried*. A model is used only if it beats two simple
baselines on later events. That matters in practice. Averages over eight synthetic logs per row:

| Events | Model | Model MAE | Per-activity average MAE | Logs where model was promoted |
| --- | --- | --- | --- | --- |
| 120 | Decision tree | 0.171 | 0.157 | 0 of 8 |
| 270 | Random forest | 0.141 | 0.146 | 2 of 8 |
| 700 | Gradient boosting | 0.126 | 0.137 | 8 of 8 |

On small logs, expect the rules and bandit to do the work. These numbers show that the pipeline
behaves sensibly on invented data; they say nothing about real children.

## Privacy

- Everything stays on your machine. The library has no network code or telemetry.
- There are no fields for names, places or notes. Children are pseudonyms such as `child-1`.
- Spreadsheet import discards every column it doesn't recognise.
- Git ignores everything in `data/` except the two synthetic samples, along with trained models.

Pseudonymous logs are still sensitive. Read [docs/privacy.md](docs/privacy.md) before sharing one.

## Roadmap

Next up are logging recommendations alongside outcomes and off-policy evaluation, then
uncertainty-aware explanations. See [docs/roadmap.md](docs/roadmap.md).

## Limitations

This is a planning aid, not developmental, medical or safety advice. Age ranges and rules are
simple defaults; an adult must judge whether an activity is safe and supervise it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under
[MIT](LICENSE).
