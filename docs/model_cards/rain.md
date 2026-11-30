# Model Card: India 3-Month Rainfall Anomaly (`rain`)

## 1. Model
| Field | Value |
| --- | --- |
| **Model key** | `rain` |
| **Registered name** | `rain_v2_3month_lgbm` |
| **Registered version** | Version 2 (`champion` alias; Version 3 registered as `pending_evaluation`) |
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
* **Time span:** 1901–2025 historical dataset (training: 1901–2002; validation: 2003–2013; test: 2014–2025). Extended 2026 dataset (through `2026-07` common feature period, 34,489 rows across 4,927 grid points) used for drift monitoring and live-demo retraining.
* **Features (23):** Spatial coordinates (`lat`, `lon`), cyclical origin month (`month_sin`, `month_cos`), 4 IMD region one-hot indicators (`northwest`, `central`, `south_peninsula`, `east_northeast`), 4 local rainfall z-score features (`rain_z_t`, `rain_z_lag1`, `rain_z_roll3`, `rain_z_roll6`), 6 Niño 3.4 features (`nino34_t`, `nino34_lag1..3`, `nino34_mean3`, `nino34_chg3`), and 5 DMI features (`dmi_t`, `dmi_lag1..3`, `dmi_mean3`).
* **Versioning:** Raw, interim, processed, reference, and retraining datasets are tracked via DVC (`.dvc` files and `dvc.lock`).

## 5. Training and Evaluation
* **Method:** LightGBM gradient-boosted trees trained on 1901–2002 origin years with 1901–2002 climatological normals (5 mm SD floor to prevent dry-season z-score blow-up).
* **Baselines & reference models:** Climatology baseline (zero anomaly), persistence model, and Ridge regression (`rain_v2_3month_ridge`).
* **Evaluation & quality gates:** Evaluated chronologically on validation (2003–2013) and unseen test (2014–2025) periods using MSE skill relative to climatology, regional/seasonal skill tables, and automated technical + eligibility gates (`precipitation/src/quality/rain_gates.py`).
* **Champion rule:** Initial registration required passing all technical gates and positive in-sample climatology eligibility. Subsequent candidates must pass all technical gates and beat the current `champion` on independent evaluation (`register_rain.py --mode compare`) before the `champion` alias is moved; candidates without independent evaluation may be registered in `pending` mode without promotion. CI downloads the approved `champion` package directly from MLflow into `model_store/rain`.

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

* **Note on 10/10 vs. 9/9 gates:** The offline v2 evaluation report (`rain_v2_3month_lgbm_gates.csv`) includes 10 gates (8 technical + unseen-test `beats_climatology` and `beats_persistence`), whereas the MLflow registry tag (`gates_passed = 9/9`) records the 9 blocking candidate-refit gates (8 technical + `in_sample_beats_climatology`).

* **Degradation experiments (B4):** Three weakened candidates were evaluated (`reports/degradation/`):
  1. **Short historical period (1901–1950):** Passed current technical/in-sample gates; remained unregistered.
  2. **No ENSO features (6 Niño 3.4 features removed):** Passed current technical/in-sample gates; remained unregistered.
  3. **Shuffled targets (seed 42):** Failed `in_sample_beats_climatology` gate and was rejected (unregistered).

## 7. Limits and Risks
* **Low seasonal predictability:** Seasonal rainfall over India has high natural variability; overall test skill is modest (`0.0216`), so responses explicitly expose `has_skill_region`, `has_skill_season`, and `has_skill`.
* **Dry-season clipping:** Converting `pred_z` back to millimetres can yield negative values (~0.1% of test rows), which are clipped at `0.0 mm` and flagged with `clipped_at_zero=true`.
* **Extrapolation &