# Architecture

## From a request to a suggestion

1. **Validate.** `schema.py` rejects anything out of range or ambiguous.
2. **Rebuild history.** `history.py` summarises this child's events from before the request.
3. **Apply hard rules.** `scoring.rule_violations` removes activities that don't suit the age, slot,
   weather, time or supervision available. Each exclusion keeps its reasons.
4. **Estimate.** Up to three estimates in [0, 1] are blended:

   | Estimate | Weight |
   | --- | --- |
   | Promoted ML model | 0.5, or 0 without one |
   | Bandit posterior mean | `0.3 * n / (n + 50)` for `n` events |
   | Rule-based weighted score | The remainder |

5. **Explore.** Thompson sampling adds a perturbation that affects ranking only.
6. **Explain.** The components that moved the score most become reasons and cautions.

The blend weights are sensible defaults, not learned values. They are set in `RecommenderConfig`.

## Decisions

### One shared replay

Leakage usually enters through history features, for example an activity's average that includes the
event being predicted. All training-time history comes from `history.replay`, which yields each
event with state from strictly earlier timestamps. Events at the same moment can't see each other,
and children never share history. Tests rewrite future outcomes and check that earlier rows don't
change.

### Shrunken averages

One wonderful session isn't proof. Activity averages are pulled towards their category, then the
child's overall average, then 0.5, as if four earlier sessions had been average.

### Temporal validation and a promotion gate

The last 20% of the timeline is the holdout. A rolling backtest covers the earlier part with
expanding windows. The model must beat both baselines on both checks:

- the global training average;
- a running per-activity average that, like the model's history features, keeps updating during the
  test period.

An unpromoted model can be saved and inspected, but the recommender ignores it. The deployed model
is refitted on all events, so its reported metrics come from a model trained on less data.

### Thompson sampling with a shared linear model

Separate bandits per activity would learn too slowly. One Bayesian linear model shares what it
learns about context fit and keeps a separate offset for each activity. Uncertain activities vary
more between draws, so they get tried; this fades with evidence.

Exploration is seeded by the config seed and the context's timestamp. Repeating a request gives the
same answer, while different moments explore differently.

### Replay instead of saved state

The event log is the only source of truth. Rebuilding is fast for household-sized logs and avoids
stale state when the catalogue or reward changes. Very large logs would need checkpoints.

## Daily rhythm

`Recommender.daily_plan` fills three slots in order and never repeats an activity:

| Slot | Options | Adjustment |
| --- | --- | --- |
| `outdoor_anchor` | 1 | None |
| `indoor_game` | 1 | None |
| `pre_bed_instrument` | 2 | Child energy capped at 2, time capped at 20 minutes |

The clock times it uses internally (10:00, 15:00, 19:00) are illustrative. For different conditions
through the day, call `recommend` once per slot. In severe weather the outdoor slot stays empty
rather than suggesting something unsuitable.
