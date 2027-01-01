# Model card

This describes the model family. Each `train` run also writes its own `*.card.json`.

## Intended use

Ranking play ideas for an adult who makes the final decision. Not for assessing development,
diagnosing, comparing children, judging parents, or deciding whether an activity is safe.

## Models

| Events | Model | Main limits on complexity |
| --- | --- | --- |
| 50-199 | Decision tree | Depth 3-5, at least 5 events per leaf |
| 200-499 | Random forest | 100 trees, at least 5 events per leaf |
| 500+ | Histogram gradient boosting | 100 rounds, 15 leaves, L2 penalty |

`--kind` overrides the choice. The default target is the [reward](data-model.md#reward).

**Inputs:** context, catalogue attributes, their fit with each other, and earlier results for the
activity and its category. Activity and child ids are not inputs.

## Evaluation

- Training events always come before test events.
- Metrics are MAE, RMSE and Spearman rank correlation, compared with two baselines.
- Promotion requires a lower MAE than both baselines on the holdout and on the rolling backtest.
- Feature importance is the holdout error increase when a feature is shuffled.

### Results on synthetic data

Averages over generator seeds 1-8. MAE is on the 0-1 reward scale. Reproduce with
`python scripts/benchmark_synthetic.py`.

| Events | Model | Model | Global average | Per-activity average | Promoted |
| --- | --- | --- | --- | --- | --- |
| 120 | Decision tree | 0.171 | 0.186 | 0.157 | 0 of 8 |
| 270 | Decision tree | 0.152 | 0.181 | 0.146 | 0 of 8 |
| 270 | Random forest | 0.141 | 0.181 | 0.146 | 2 of 8 |
| 270 | Gradient boosting | 0.144 | 0.181 | 0.146 | 3 of 8 |
| 700 | Random forest | 0.127 | 0.185 | 0.137 | 8 of 8 |
| 700 | Gradient boosting | 0.126 | 0.185 | 0.137 | 8 of 8 |

The data comes from an invented formula, so these results test the software, not its usefulness for
real families. Real logs are messier, and children change.

## Limitations

- **Selection bias.** Only activities someone chose have outcomes. Metrics show how well the model
  predicts logged choices, not how good its own choices would be.
- **Subjective ratings.** One adult's mood affects both enjoyment and stress scores.
- **Drift.** Interests change in weeks. Retrain regularly and expect old results to age.
- **Small holdouts.** At 100 events the holdout has 20, so promotion can still be luck.
- **Associations only.** A reason describes what influenced the score, not what causes a good time.

## Why not a neural network yet

A single family's log is far smaller than the number of parameters in even a modest network. Tree
models suit small tabular data and are easier to inspect. The conditions for reconsidering are in
the [roadmap](roadmap.md#neural-networks-and-embeddings).
