# Drift threshold sensitivity

20 batches of 1000 simulated requests per model and scenario, each compared with the training data by Evidently's DataDriftPreset.

| model | scenario | batches | watched columns | drift share (lowest to highest) | DRIFT at 20% | DRIFT at 30% | DRIFT at 40% | DRIFT at 50% |
|---|---|---|---|---|---|---|---|---|
| m1 | normal | 20 | 4 | 0% to 25% | 1 of 20 | 0 of 20 | 0 of 20 | 0 of 20 |
| m1 | drift | 20 | 4 | 75% to 100% | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |
| m2 | normal | 20 | 3 | 0% to 0% | 0 of 20 | 0 of 20 | 0 of 20 | 0 of 20 |
| m2 | drift | 20 | 3 | 100% to 100% | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |
| m3 | normal | 20 | 8 | 0% to 0% | 0 of 20 | 0 of 20 | 0 of 20 | 0 of 20 |
| m3 | drift | 20 | 8 | 62% to 62% | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |

The verdict CHANGES with the threshold for at least one batch: see the rows where the count differs between columns. The choice of 30% matters there and needs its own justification.

The scenarios are our own simulations (src/monitoring/models/); this measures them, not every possible drift.
