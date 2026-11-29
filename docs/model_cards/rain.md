# Model Card: India 3-Month Rainfall Anomaly (`rain`)

## 1. Model
| Field | Value |
| --- | --- |
| **Model key** | `rain` |
| **Registered name** | `rain_v2_3month_lgbm` |
| **Registered version** | Version 2 (`champion` alias) *(update if Version 3 is promoted in B5)* |
| **Algorithm & library** | LightGBM 4.7.0 |
| **Owner** | Sharanya |
| **Date** | 2026-11-29 |

## 2. Purpose and Intended Use
Predicts the **three-month cumulative rainfall anomaly** (months $t+1$ to $t+3$ after origin month $t$) across India on a $0.25^\circ \times 0.25^\circ$ grid (4,927 grid points), expressed as a standardised anomaly (`pred_z`) relative to the 1901–2002 climatological normal and converted to millimetres (`pred_anom_mm`, `pred_total_mm`). Intended for climate-awareness dashboards, regional seasonal outlook exploration, and MLOps monitoring demonstrations.

## 3. Not Intended For
* Short-range or single-month weather forecasting, flood warnings, or disaster response.
* Operational agricultural, insurance, or reservoir decisions without domain verification—especially where `has_skill` is `false`.
* Locations outside the $0.25^\circ$ Indian rainfall grid (requests farther than $0.25^\circ$ from any grid point are rejected with HTTP 422).

## 4. Data
* **Sources & attribution:** India Meteorological Department (IMD) $0.25^\circ$ gridded rainfall data; NOAA ERSSTv5 Niño 3.4 index; NOAA/HadISST Dipole Mode Index (DMI).
* **Time span:** 1901–2025 historical dataset (training: 1901–2002; validation: 2003–2013; test: 2014–2025). Extended 2026 dataset (through `2026-07` common feature period, 34,489 rows across 4,927 grid points) used for drift monitoring and retraining.
* **Features (23):** Spatial coordinates (`lat`, `lon`), cyclical origin month (`month_sin`, `month_cos`), 4 IMD region one-hot indicators (`northwest`, `central`, `south_peninsula`, `east_northeast`), 4 local rainfall z-score features (`rain_z_t`, `rain_z_lag1`, `rain_z_roll3`, `rain_z_roll6`), 6 Niño 3.4 features (`nino34_t`, `nino34_lag1..3`, `nino34_mean3`, `nino34_chg3`), and 5 DMI features (`dmi_t`, `dmi_lag1..3`, `dmi_mean3`).
* **Versioning:** Raw, interim, processed, reference, and retraining datasets are tracked via DVC (`.dvc` files and `dvc.lock`).

## 5. Training and Evaluation
* **Method:** LightGBM gradient-boosted trees trained on 1901–2002 origin years with 1901–2002 climatological normals (5 mm SD floor to prevent dry-season z-score blow-up).
* **Baselines & reference models:** Climatology baseline (zero anomaly), persistence model, and Ridge regression (`rain_v2_3month_ridge`).
* **Evaluation & quality gates:** Evaluated chronologically on validation (2003–2013) and unseen test (2014–2025) periods using MSE skill relative to climatology, regional/seasonal skill tables, and automated technical + eligibility gates (`precipitation/src/quality/rain_gates.py`).
* **Champion rule:** Initial registration required passing all technical gates and positive in-sample climatology eligibility. Subsequent candidates must pass all technical gates and beat the current `champion` on independent evaluation (`register_rain.py --mode compare`) before the `champion` alias is moved. CI downloads the approved `champion` package directly from MLflow into `model_store/rain`.

## 6. Performance
* **Unseen test MSE skill (2014–2025):** `0.0216` (small positive skill overall; forecasts in regions or seasons without statistically positive skill are flagged with `has_skill=false`).
* **Gate table (`reports/registry/rain_v2_3month_lgbm_gates.csv` — 10/10 passed):**

| Gate | Value | Threshold | Passed | Reason |
| --- | --- | --- | --- | --- |
| `feature_order` | `0.0` | `0.0` | True | Model feature names match `feature_list.json` |
| `beats_climatology` | `0.0035` | `> 0.0` | True | Test skill and 95% lower bound beat climatology |
| `beats_persistence` | `0.635` | `> 0.0` | True | Test skill minus damped persistence skill > 0 points |
| `finite_outputs` | `0.0` | `0.0` | True | Zero NaN or infinite predictions |
| `max_abs_z` | `2.442` | `<= 6.0` | True | Maximum `|pred_z|` within extreme-row cutoff |
| `negative_mm_share` | `0.0012` | `<= 0.01` | True | Share of rows clipped at 0 mm is 0.12% (<= 1%) |
| `max_total_mm` | `0.533` | `<= 1.0` | True | Predicted total within 1.0x largest observed training 3-month total |
| `deterministic` | `0.0` | `0.0` | True | Identical outputs across repeated calls and reloaded model |
| `no_future_data` | `2.50e-08` | `<= 1e-06` | True | Rebuilt lookup without future months matches (no leakage) |
| `normals_train_only` | `5.00e-05` | `<= 0.001` | True | Package normals match 1901–2002 training normals only (no leakage) |

* **Degradation experiments (B4):** Three weakened candidates were evaluated (`reports/degradation/`):
  1. **Short historical period (1901–1950):** Passed current technical/in-sample gates; remained unregistered.
  2. **No ENSO features (6 Niño 3.4 features removed):** Passed current technical/in-sample gates; remained unregistered.
  3. **Shuffled targets (seed 42):** Failed `in_sample_beats_climatology` gate and was rejected (unregistered).

## 7. Limits and Risks
* **Low seasonal predictability:** Seasonal rainfall over India has high natural variability; overall test skill is modest (`0.0216`), so responses explicitly expose `has_skill_region`, `has_skill_season`, and `has_skill`.
* **Dry-season clipping:** Converting `pred_z` back to millimetres can yield negative values (~0.1% of test rows), which are clipped at `0.0 mm` and flagged with `clipped_at_zero=true`.
* **Extrapolation & input bounds:** Origins after September 2025 are flagged `beyond_test_period=true`. Requests outside observed 1901–2025 feature ranges (plus margin) are rejected with HTTP 422.
* **Runtime package sensitivity:** Lookup features must be loaded as `float32` (matching training precision) to avoid crossing tree split thresholds.

## 8. Monitoring
* **Prediction logging & metrics:** `GET /rain/forecast` and `POST /rain/predict` log every request to `logs/predictions.jsonl` with `model="rain"`, served version, `lat`, `lon`, origin `month`, all 15 time features, `pred_z`, and warning flags (`clipped_at_zero`, `low_skill`, `beyond_test_period`). Prometheus scrapes `/metrics` for request counts, latency, `model_info`, out-of-range flags, rolling 100-prediction mean, and drift gauges.
* **Monitored columns (8):** `rain_z_t`, `rain_z_roll3`, `rain_z_roll6`, `nino34_t`, `nino34_mean3`, `nino34_chg3`, `dmi_t`, `dmi_mean3`.
* **Grouped drift comparison:** Uses a 5,000-row 1901–2025 reference table stratified across 16 `region × season` groups (`reports/monitoring/rain/reference_dataset.parquet`). `drift_check.py` derives `region` (nearest $0.25^\circ$ grid point) and `season` (from origin `month`) and builds a matched reference in the exact group proportions of incoming traffic so seasonal shifts are not misclassified as drift.
* **Drift rule & sensitivity (B7):** Evidently `DataDriftPreset` flags drift when **≥30%** of monitored columns drift (3+ of 8). Threshold sensitivity across 5 random seeds per batch size (`reports/monitoring/n{200,500,1000}/threshold_sensitivity_rain.{md,csv}`):
  * `n=200`: `normal` 25%–88% (2/5 false alarms at 30%), `drift` 75%–100% (5/5 detected at all thresholds) — too small across 16 `region × season` groups.
  * `n=500`: `normal` 0%–38% (1/5 false alarms at 30%; 0/5 at 40%–50%), `drift` 75%–100% (5/5 detected at all thresholds).
  * `n=1000` (production window): `normal` 0%–25% (`0/5` false alarms at 30%, 40%, 50%; `1/5` at 20%), `drift` 75%–100% (`5/5` detected at all thresholds). **30%** is the lowest clean threshold at `n=1000`, with no false alarms and no misses.
* **Retraining trigger:** Drift is a monitoring signal only—`RETRAIN_COMMAND` runs `precipitation/src/training/run_retraining.py` to build data, refit a candidate, run gates, and validate the serving package without automatically registering or promoting a new champion.

## 9. Version History
| Version | Status | Training Period | Reason for Change |
| --- | --- | --- | --- |
| **1** | Retired | 1901–2002 | Initial serving package committed under root `rain_package/`. |
| **2** | `champion` | 1901–2002 | Final LightGBM 4.7.0 run (`rain_v2_lgbm_final_b`) with MLflow artifact-based serving package downloaded by CI into `model_store/rain`. |
| **3** *(if registered in B5)* | [FILL: `champion` / `pending`] | [FILL: e.g. 1901–2026] | [FILL: Retrained after 2026 drift detection; gate & comparison outcome.] |