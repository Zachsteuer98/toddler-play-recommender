# Roadmap

There are no dates here. Each step depends on evidence from the one before.

## Now: trustworthy basics

Event schema, hard rules, weighted score, tree models with temporal validation, a contextual
bandit, explanations and a command line.

## Next: learn from recommendations

- **Log what was suggested**, not only what was played, with the policy version and the probability
  of each suggestion.
- **Off-policy evaluation.** Those probabilities make it possible to estimate how a new policy would
  have performed before using it.
- **Quick event logging** from the command line.
- **Learned blend weights** in place of today's fixed defaults.
- **Drift handling**, such as giving recent events more weight.

## Later: better decisions

- Confidence ranges in explanations.
- Variety across a whole day or week.
- Materials on hand as a hard rule.
- Separate predictions for each outcome, so families can adjust priorities without retraining.

## Neural networks and embeddings

Consider these only when all of the following are true:

1. There are at least 500-1000 events, ideally from many families with consent.
2. Gradient boosting has stopped improving as data grows.
3. The network beats it in the same temporal validation, across several seeds.
4. Suggestions can still be explained.

The likely benefit is activity embeddings that transfer between children. A single family's log is
unlikely to justify one.

## Not planned

Developmental scoring, comparing children, advertising, or cloud storage of family data.
