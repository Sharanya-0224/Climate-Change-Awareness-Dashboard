# Governance

Governance answers four questions about every model we serve:

1. **Where did it come from?** Which data, which version of the data, which code.
2. **Who decided it may go live, and by which rules?**
3. **How do we notice when it goes wrong, and what happens then?**
4. **How do we undo a change?**

Each answer below points to the place where the evidence is kept, so anyone can check it
instead of taking our word for it. This file covers all four models:

| Key | Registered name | Owner |
|---|---|---|
| m1 | `m1_country_emissions` | Sara |
| m2 | `m2_co2_growth` | Sara |
| m3 | `m3_india_temperature` | Sara |
| rain | `rain_v2_3month_lgbm` | Sharanya (see the Rain section) |

---

## 1. Data

**Sources (m1–m3).** All public environmental records:

| Model | Data | File in `data/raw` |
|---|---|---|
| m1 | Our World in Data CO2 dataset (country emissions, population, GDP) | `emissions/owid-co2-data.csv` |
| m2 | Global Carbon Budget 2026 (world emissions), NOAA Mauna Loa CO2 yearly means, NOAA Niño 3.4 index | `emissions/Global_Carbon_Budget_2026.xlsx`, `co2_annmean_mlo.txt`, `detrend.nino34.ascii.txt` |
| m3 | IMD gridded monthly temperature, NOAA CO2, NOAA Niño 3.4 | `imd/`, `smoothedco2.txt`, `co2_annmean_mlo.txt`, `detrend.nino34.ascii.txt` |

**No personal data.** Every input is a climate or economic number (CO2, population change,
El Niño index, latitude/longitude of a grid square). The prediction log holds the same.

**Versioned with DVC.** `data/raw` and every built table are tracked by DVC. `dvc.lock`
(in git) holds an md5 fingerprint of each file, so the exact data behind any commit can be
fetched again from the DagsHub DVC remote.

**Rules we keep.**
- Missing values are never filled or invented. Rows without the needed values are dropped.
- Files in `data/raw` are never edited by hand. They are only replaced by a newer official
  release of the same source, and the change goes through `dvc repro` and a commit.
- The m2 table drops projection rows (the Global Carbon Budget's estimate for the current
  year); only observed years are used.

---

## 2. Model versions and the registry

Models live in the **MLflow model registry on DagsHub**. Every registered version keeps:

- the training run (code, parameters, metrics, gate results as `gates/<name>_gates.csv`);
- the data fingerprint it was trained on (tag `data_md5`; rain uses `dataset_md5`);
- `training_years`, `champion_model` (which recipe won), `gates`.

Two **aliases** decide what is served:

| Alias | Meaning |
|---|---|
| `champion` | The version the live API loads (`models:/<name>@champion`). |
| `challenger` | A newly built version that passed every gate and is **waiting for a person**. |

Why versioning matters: without it we could not say which model gave an answer last week,
compare a new model with the one it would replace, or go back to it.

---

## 3. Release rules (how a version becomes champion)

A new version has to clear three hurdles, in order. Failing any one stops it.

**a. Champion rule (fixed before training).** Several recipes are trained and examined on
years they never saw (walk-forward exams). A recipe becomes the champion candidate only if
it beats the reference by **at least 5 points of average skill** and **wins at least 2 of
the 3 exams**. The rule was written before the results were known.

**b. Quality gates** (`src/quality/gates.py`, run by `src/models/register_champions.py`).
Every gate must pass or nothing is registered:

| Gate | m1 | m2 | m3 | What it checks |
|---|---|---|---|---|
| `champion_rule` | yes | yes | yes | the model is the one the rule chose |
| `reproduces_exam` | yes | | | rerunning the exam gives the logged skill (within 0.5 points) |
| `beats_baseline` | yes | yes | yes | better than the simple baseline (no change / last year / every month normal) |
| `win_rate` | yes | | | beats "emissions stay the same" in at least half the cases |
| `hit_rate` | | yes | yes | at least half the yearly values within 0.3 ppm (m2) or 0.2 °C (m3) |
| `no_missing_outputs` | yes | yes | yes | no empty or infinite predictions |
| `physical_range` | yes | yes | yes | predictions stay near the range ever observed |
| `deterministic` | yes | yes | yes | the same input always gives the same answer |
| `hidden_regions` | | | yes | still has skill on regions held out of training |
| `not_worse_than_champion` | yes | yes | yes | only when a champion already serves: no worse than it |

`direction_hit_rate_info` (m2, m3) is reported for information and never blocks.

**c. Human approval.** A version that passes is registered as `challenger`, never as
`champion`. Training and registration scripts **never move the champion alias**. Only
`src/models/promotion.py` does, started by a person through the **Promote** workflow
(GitHub → Actions → Promote → action `approve`). The person's name, the time and the
reason are stored as tags on the version (`approved_by`, `approved_at`,
`previous_champion_version`). The very first version of a model is the one exception: with
nothing serving yet, it becomes champion directly.

After approval the Promote workflow redeploys the API and **checks that `/health` on the
live API reports the new version**. If it does not, the run fails red.

---

## 4. Rollback

Anyone with access can undo a promotion with one action:

- GitHub → Actions → **Promote** → action `rollback`, model, reason.
- Same as `python3 src/models/promotion.py rollback <model> --by <name> --reason "<why>"`.

The champion alias moves back to `previous_champion_version`; nothing is retrained. The
version that was undone is tagged `promotion_status=rolled_back` with who, when and why,
and the API is redeployed and its live version checked.

A challenger can also be **rejected** before it goes live (`action: reject`). A rejected
version is not built again from the same data unless the person allows it
(`allow_rebuild`, for a version rejected because of how it was built, not what it learned).

**Tested, not just written down:** on m3, version 4 was approved (live in 5 min 12 s,
version verified) and then rolled back to version 2 (5 min 23 s). Both runs are on the
Actions tab.

---

## 5. Monitoring and response

**What is watched.** Every prediction is logged with model name, version and inputs
(Loki, Grafana Cloud, kept 14 days). API traffic, errors, latency and memory go to
Prometheus. The Grafana dashboard shows both.

**What is deliberately not logged.** The website's charts and maps ask the model for many
points at once (`POST /m1/path`, `/m2/split`, `/m3/split`: up to 900 points for a city chart,
344 for the India map). These read-only calls are not written to the prediction log, so
they cannot crowd real requests out of the drift check's 1,000-prediction window. The
user's own prediction is always logged.

**Drift rule.** Every week (GitHub Actions, *Weekly monitoring*) the last 1,000 live
predictions of each model are compared with its training data using Evidently. **DRIFT
when 30% or more of a model's watched inputs have drifted.** Fewer than 500 predictions
(rain: 1,000) gives "not checked", which is not an error.

**Alerts** (Grafana, e-mail to the team): Model drift, API failing, API down or partial,
Memory high.

**What happens after a check** (the decision step of the weekly run):

| Drift? | New data? | Decision |
|---|---|---|
| yes | yes | retrain (urgent) |
| no | yes | retrain (routine) |
| yes | no | alert only |
| no | no | nothing |

Drift on its own never retrains: live predictions have no true answers, so there is
nothing new to learn from. "New data" means the data fingerprint in `dvc.lock` differs from
the champion's `data_md5`. If that cannot be read, the answer is treated as "no"; we never
guess "yes". Only one build is made per data version, so a waiting or rejected challenger
is not rebuilt every week.

Retraining (m1–m3) runs on GitHub, not on a laptop, and ends with a challenger waiting for
approval (section 3c). Nothing in this loop can change what is live by itself.

---

## 6. Access and secrets

- Tokens and passwords live only in the Render environment, GitHub repository secrets
  (`MLFLOW_TRACKING_*`, `LOKI_*`, `DOCKERHUB_*`, `RENDER_DEPLOY_HOOK`) and each person's
  local `.env` / DVC config. They are never written into code, the repo or chat.
- `.env` is never committed. The Loki read token used by the weekly check is separate from
  the write token the API uses.
- Promotions run only from the Promote workflow or `promotion.py`, which needs registry
  credentials, so a visitor to the website cannot change a model.

---

## 7. Audit trail: where each record lives

| Question | Where to look |
|---|---|
| Which data did version N learn from? | MLflow tags `data_md5`, `training_years`; `dvc.lock` in the commit |
| Did it pass the gates? | MLflow run → `gates/<name>_gates.csv`; tag `gates` |
| Who approved, rejected or rolled it back, and why? | MLflow version tags (`approved_by`, `rejected_*`, `rolled_back_*`); the Promote run page |
| What did the weekly check find and decide? | Weekly monitoring run page (Steps 1–5), artifacts `step1-drift`, `step3-decisions`, `step4-retraining` |
| Which version answered a given request? | Loki prediction log (model, version, inputs, scenario) |
| What was deployed when? | CI / Promote run pages; Render deploy history |

---

## 8. Responsible use

Each model has a model card with its data, recipes, exam results, gates, monitoring and
limits: [m1](model_cards/m1.md), [m2](model_cards/m2.md), [m3](model_cards/m3.md),
[rain](model_cards/rain.md).

**Intended for:** climate-awareness dashboards, exploring "what if" scenarios, and
demonstrating MLOps monitoring.

**Not intended for:** policy, planning, financial or safety decisions; forecasting a
specific day's weather.

**Known limits, shown to the user:**
- m1 flags answers further ahead than the exams tested (`beyond_tested_horizon`).
- m3 flags CO2 levels above anything it was trained on (`beyond_training_range`); the
  highest trained value is stored with the model.
- The served model is refit on all years, so its honest test is the years that arrive
  after it was trained.

**Simulated traffic is labelled.** The demo's normal and drift batches carry the header
`X-Scenario`, and the drift values are our choice for a clear demonstration, not
measurements.

---

## 9. Roles

| Role | Who | Can do |
|---|---|---|
| Owner, m1–m3 pipeline | Sara | train, register challengers, approve, reject, roll back m1–m3 |
| Owner, rain | Sharanya (`Sharanya-0224`) | the same for rain |
| Weekly monitoring job | GitHub Actions | check drift, decide, retrain m1–m3, register a challenger. **Cannot** approve. |
| Visitor | anyone | use the dashboard; cannot change any model |

---

## Rain Model (`rain` / `rain_v2_3month_lgbm`)

*Written by Sharanya.*

### Data Sources & Terms of Use
- **Rainfall:** India Meteorological Department (IMD) $0.25^\circ \times 0.25^\circ$ gridded daily/monthly rainfall (1901–2025 historical; 2026 extension for monitoring/retraining).
- **Climate Indices:** NOAA ERSSTv5 Niño 3.4 index and NOAA/HadISST Dipole Mode Index (DMI).
- **Versioning & Privacy:** All datasets are public environmental records containing no personal data, tracked via DVC (`.dvc` files and `dvc.lock`).

### Intended Use & Prohibitions
- **Intended for:** Climate-awareness dashboards, regional seasonal outlook exploration, and MLOps monitoring demonstrations.
- **Not intended for:** Short-range weather forecasting, flood warnings, disaster response, or operational agricultural/insurance/reservoir decisions without domain verification—especially when `has_skill` is `false`.
- **Geographic boundary:** Requests farther than $0.25^\circ$ from the 4,927-point Indian rainfall grid are rejected with HTTP 422.

### Quality Gates & Challenger Policy
- Every retrained candidate must pass all blocking technical gates (feature order, finite outputs, negative-mm share $\le 1\%$, max total ratio $\le 1.0$, determinism, no future-data leakage, train-only normals) plus independent candidate-vs-champion comparison before receiving the `challenger` alias (`promotion_status=pending_approval`).
- Training and registration scripts (`run_retraining.py`, `register_rain.py`) **never** move the `champion` alias.

### Human Approval & Rollback
- **Approver:** Sharanya (`Sharanya-0224`) reviews the challenger's gate report, comparison CI, and MLflow run before promoting via `python3 src/models/promotion.py approve rain --by Sharanya-0224`.
- **Deployment:** CI downloads `models:/rain_v2_3month_lgbm@champion` and redeploys Render only after approval.
- **Rollback:** `python3 src/models/promotion.py rollback rain --by Sharanya-0224 --reason "<reason>"` moves `champion` back to `previous_champion_version` and triggers CI redeployment.

### Monitoring & Drift Rules
- **Minimum window:** 1,000 live predictions (verified across 20 seeds in `reports/monitoring/n1000/threshold_sensitivity_rain.md` with 0/20 false alarms and 20/20 drift detections at the 30% threshold).
- **Grouped comparison:** Evidently compares incoming traffic against a 5,000-row 1901–2025 reference stratified across 16 `region × season` groups.
- **Retraining rule:** Drift alone triggers an email alert only; retraining runs on the laptop only when newer real data is also present (`current_data_fingerprint()` differs from the champion's `dataset_md5`).

---

## Known gaps (what we have not done)

- **Traffic is simulated.** The API has no real users yet, so live accuracy cannot be
  measured; drift is detected, and degradation is measured on old years instead
  (`src/monitoring/degradation.py`).
- **Deployment is replace-in-place** with a health check, not canary or blue-green. A bad
  model is caught by the gates and by the live version check, and undone by rollback.
- **The approver's name can show as `***`** on the GitHub run page when it matches a stored
  secret (GitHub hides secret values). The MLflow tags hold the real value.
- **Grafana Cloud is on a trial**; after it ends the stack should fall back to the free plan.
