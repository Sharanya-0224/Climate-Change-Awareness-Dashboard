# Drift threshold sensitivity

5 batches of 200 simulated requests per model and scenario, each compared with the training data by Evidently's DataDriftPreset.

| model | scenario | batches | watched columns | drift share (lowest to highest) | DRIFT at 20% | DRIFT at 30% | DRIFT at 40% | DRIFT at 50% |
|---|---|---|---|---|---|---|---|---|
| m1 | normal | 5 | 4 | 0% to 75% | 4 of 5 | 3 of 5 | 3 of 5 | 3 of 5 |
| m1 | drift | 5 | 4 | 75% to 75% | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| m2 | normal | 5 | 3 | 0% to 0% | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
| m2 | drift | 5 | 3 | 100% to 100% | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| m3 | normal | 5 | 8 | 0% to 38% | 3 of 5 | 2 of 5 | 0 of 5 | 0 of 5 |
| m3 | drift | 5 | 8 | 62% to 75% | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |

The verdict CHANGES with the threshold for at least one batch: see the rows where the count differs between columns. The choice of 30% matters there and needs its own justification.

The scenarios are our own simulations (src/monitoring/models/); this measures them, not every possible drift.
