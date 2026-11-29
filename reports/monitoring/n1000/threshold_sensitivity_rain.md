# Drift threshold sensitivity

20 batches of 1000 simulated requests per model and scenario, each compared with the training data by Evidently's DataDriftPreset.

| model | scenario | batches | watched columns | drift share (lowest to highest) | DRIFT at 20% | DRIFT at 30% | DRIFT at 40% | DRIFT at 50% |
|---|---|---|---|---|---|---|---|---|
| rain | normal | 20 | 8 | 0% to 25% | 1 of 20 | 0 of 20 | 0 of 20 | 0 of 20 |
| rain | drift | 20 | 8 | 62% to 100% | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |

## Mistakes per threshold, all models together

| threshold | false alarms (normal called DRIFT) | missed (drift called no drift) |
|---|---|---|
| 20% | 1 of 20 | 0 of 20 |
| 30% | 0 of 20 | 0 of 20 |
| 40% | 0 of 20 | 0 of 20 |
| 50% | 0 of 20 | 0 of 20 |

The lowest threshold with no false alarm and no miss in these batches is 30%. Lower thresholds call some normal batches DRIFT (see the table above). Choosing the lowest clean threshold keeps the detector as sensitive as it can be without false alarms on this traffic. With 20 batches per row, 'none seen' means rare, not impossible.

The scenarios are our own simulations (src/monitoring/models/); this measures them, not every possible drift.
