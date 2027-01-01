# Data model

All 1-5 scales run from low to high. Files can be CSV or JSON (a list of objects).

## Activity

One row per activity in the catalogue.

| Field | Type | Notes |
| --- | --- | --- |
| `activity_id` | id | Lowercase letters, digits, `-`, `_` |
| `name` | text | Generic name |
| `category` | enum | `gross_motor`, `fine_motor`, `sensory`, `pretend`, `puzzle`, `music`, `nature`, `art` |
| `outdoor` | bool | |
| `energy` | 1-5 | Physical intensity |
| `min_age_months`, `max_age_months` | 0-72 | Inclusive |
| `typical_minutes` | 1-240 | Play time without setup |
| `setup_minutes` | 0-120 | |
| `mess`, `parent_effort` | 1-5 | |
| `close_supervision` | bool | Ruled out when parent energy is 1 |
| `slots` | list | `outdoor_anchor`, `indoor_game`, `pre_bed_instrument`; separated by `\|` |

## Play event

One row per session.

**Context, known before choosing**

| Field | Type | Notes |
| --- | --- | --- |
| `timestamp` | ISO 8601 | Local time; UTC offsets are rejected |
| `child_key` | id | Pseudonym such as `child-1` |
| `child_age_months` | 0-72 | |
| `slot` | enum | An activity slot or `any` |
| `weather` | enum | `clear`, `cloudy`, `rain`, `snow`, `hot`, `cold`, `severe` |
| `child_energy`, `parent_energy` | 1-5 | |
| `available_minutes` | 1-480 | |

**Choice and outcome**

| Field | Type | Notes |
| --- | --- | --- |
| `event_id` | id | Unique |
| `activity_id` | id | Must exist in the catalogue |
| `enjoyment` | 1-5 | |
| `engagement_minutes` | 0-480 | |
| `repeat_requested` | bool | Asked for more or for it again |
| `parent_stress` | 1-5 | Parent ease is `6 - stress` |

Log sessions that went badly too. A log of successes teaches the system that everything works.

## Reward

| Outcome | Scaled to 0-1 as | Default weight |
| --- | --- | --- |
| Enjoyment | `(rating - 1) / 4` | +0.45 |
| Engagement | `minutes / min(typical, available)`, capped at 1 | +0.25 |
| Repeat requested | 0 or 1 | +0.15 |
| Parent stress | `(rating - 1) / 4` | -0.15 |

The weighted sum is shifted and scaled to [0, 1], which doesn't change any ranking. Models can also
be trained on each outcome with `train --target`, but recommendations need `reward`.

## Importing from Google Sheets

Choose **File > Download > CSV**, then:

```bash
toddler-play import-sheet --input private/export.csv \
  --activities data/sample_activities.csv --output private/events.csv
```

Header matching ignores case, punctuation and anything in parentheses.

| Field | Accepted headers |
| --- | --- |
| `timestamp` | Timestamp, Date, Played at |
| `activity_id` | Activity, Activity ID, Game |
| `child_age_months` | Child age months, Child age, Age months |
| `slot` | Slot, Rhythm slot (optional) |
| `weather` | Weather |
| `child_energy` | Child energy |
| `parent_energy` | Parent energy |
| `available_minutes` | Available minutes, Time available |
| `enjoyment` | Enjoyment, Enjoyment rating |
| `engagement_minutes` | Engagement minutes, Minutes played, Engagement |
| `repeat_requested` | Repeat requested, Asked again, Repeat |
| `parent_stress` | Parent stress, Stress |
| `parent_ease` | Parent ease, Ease (converted to stress) |

- Every other column is discarded and its header listed.
- Dates need a time of day. Use `--date-order dmy` for day-first dates.
- Activities must match a catalogue id or name.
- Ids come from row position, so append rows to the sheet rather than reordering it.
- A matrix with one row per game can become a catalogue, but it contains no events. Don't invent
  events from its ratings.
