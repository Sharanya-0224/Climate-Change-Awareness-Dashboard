"""
monitoring: everything that watches the models after deployment (Phase 3).

API side (runs inside the container, light: no Evidently needed)
  logging_setup.py   Python logging format for the whole app
  prediction_log.py  one JSON line per prediction -> logs/predictions.jsonl
  metrics.py         Prometheus numbers served at /metrics

Laptop side (needs Evidently, run by hand or by a schedule)
  drift_check.py     compares recent predictions' inputs with the training data
  simulate.py        sends fake production traffic, normal or drifted
  retrain_trigger.py retrains when the latest drift check says so

Per-model details (columns watched, reference data, scenarios, retrain commands)
live in monitoring/models/ : climate.py (m1, m2, m3) and rain.py (rain).
"""
