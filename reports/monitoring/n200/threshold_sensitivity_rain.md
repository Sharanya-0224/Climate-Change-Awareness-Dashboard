# Drift threshold sensitivity

5 batches of 200 simulated requests per model and scenario, each compared with the training data by Evidently's DataDriftPreset.

| model | scenario | batches | watched columns | drift share (lowest to highest) | DRIFT at 20% | DRIFT at 30% | DRIFT at 40% | DRIFT at 50% |
|---|---|---|---|---|---|---|---|---|
| rain | normal | 5 | 8 | 25% to 88% | 5 of 5 | 2 of 5 | 1 of 5 | 1 of 5 |
| rain | drift | 5 | 8 | 75% to 100% | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |

## Mistakes per threshold, all models together

| threshold | false alarms (normal called DRIFT) | missed (drift called no drift) |
|---|---|---|
| 20% | 5 of 5 | 0 of 5 |
| 30% | 2 of 5 | 0 of 5 |
| 40% | 1 of 5 | 0 of 5 |
| 50% | 1 of 5 | 0 of 5 |

No threshold separates normal from drifted batches without mistakes at this batch size: use a larger batch (--n) and look at which model fails. With 5 batches per row, 'none seen' means rare, not impossible.

The scenarios are our own simulations (src/monitoring/models/); this measures them, not every possible drift.
