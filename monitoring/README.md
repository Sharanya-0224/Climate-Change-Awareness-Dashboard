# Monitoring (Phase 3)

Local stack: the API, Prometheus (stores the numbers) and Grafana (draws them).
All commands from the **repo root** with `venv312` active, unless it says `cd monitoring`.

## Start

```bash
python3 src/api/download_models.py        # once: fills model_store/
mkdir -p logs reports/monitoring
cd monitoring && docker compose up -d --build && cd ..
```

| What | Address |
|---|---|
| API docs | http://127.0.0.1:8000/docs |
| Raw metrics | http://127.0.0.1:8000/metrics |
| Prometheus | http://127.0.0.1:9090 (Status → Targets: `climate-api` UP) |
| Grafana | http://127.0.0.1:3000 (dashboard "Climate MLOps") |

## The drift demo (one model, e.g. m3)

```bash
# 1. normal traffic, then check: expect "no drift"
python src/monitoring/simulate.py --model m3 --scenario normal --n 1000 --seed 1
python src/monitoring/drift_check.py --model m3

# 2. drifted traffic, then check: expect "DRIFT DETECTED"
python src/monitoring/simulate.py --model m3 --scenario drift --n 1000 --seed 2
python src/monitoring/drift_check.py --model m3

# 3. the trigger decides what to do (dry run first)
python src/monitoring/retrain_trigger.py --model m3 --dry-run
```

Evidence it leaves behind (commit `reports/monitoring/`, never `logs/`):

- `reports/monitoring/m3/drift_<time>.html`: Evidently's report, per column
- `reports/monitoring/m3/drift_latest.json`: the summary Grafana shows
- `reports/monitoring/m3/drift_history.csv`: every check, in order
- `reports/monitoring/retraining_log.csv`: every trigger decision

## Contracts (shared with the rain model)

- **Model keys:** `m1`, `m2`, `m3`, `rain`
- **Prediction log:** call `monitoring.prediction_log.log_prediction(...)`, which writes one JSON line to `logs/predictions.jsonl`
- **Per-model file:** `src/monitoring/models/<file>.py` provides `MONITORED_COLUMNS`, `load_reference()`, `scenario_requests(scenario, n, seed=None)` and `RETRAIN_COMMAND`
- **Drift rule:** Evidently `DataDriftPreset` on the last 1,000 predictions (at least 500). Drift is declared when at least 30% of the watched columns drift. Both numbers come from a measurement: `reports/monitoring/threshold_sensitivity*.md`.

## Stop

```bash
cd monitoring && docker compose down      # add -v to also delete stored metrics/dashboards state
```
