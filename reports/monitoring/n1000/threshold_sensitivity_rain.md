# Drift threshold sensitivity

5 batches of 1000 simulated requests per model and scenario, each compared with the training data by Evidently's DataDriftPreset.

| model | scenario | batches | watched columns | drift share (lowest to highest) | DRIFT at 20% | DRIFT at 30% | DRIFT at 40% | DRIFT at 50% |
|---|---|---|---|---|---|---|---|---|
| rain | normal | 5 | 8 | 0% to 25% | 1 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
| rain | drift | 5 | 8 | 75% to 100% | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |

## Mistakes per threshold, all models together

| threshold | false alarms (normal called DRIFT) | missed (drift called no drift) |
|---|---|---|
| 20% | 1 of 5 | 0 of 5 |
| 30% | 0 of 5 | 0 of 5 |
| 40% | 0 of 5 | 0 of 5 |
| 50% | 0 of 5 | 0 of 5 |

The lowest threshold with no false alarm and no miss in these batches is 30%. Lower thresholds call some normal batches DRIFT (see the table above). Choosing the lowest clean threshold keeps the detector as sensitive as it can be without false alarms on this traffic. With 5 batches per row, 'none seen' means rare, not impossible.

The scenarios are our own simulations (src/monitoring/models/); this measures them, not every possible drift.
