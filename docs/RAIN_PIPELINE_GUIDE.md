# Plugging the rain model into the retraining loop

For Sharanya (and her coding agent). Written 30 November 2026, after the loop ran end to end
for Model 3 from the GitHub button. It says what the shared loop does, what rain already has,
the four things rain still needs, and the common work that is open.

## 1. What the shared loop does

One workflow, `.github/workflows/monitor.yml` ("Weekly monitoring"), runs every Monday and from
the **Run workflow** button. For all four models it does:

| Step | File | What it does |
|---|---|---|
| 1. Drift check | `src/monitoring/weekly_monitor.py` | last 1,000 live predictions vs training data (Evidently), 30% rule, result published to Grafana |
| 2. New data? | `src/monitoring/data_check.py` | compares the data fingerprint stored on the champion with the data's fingerprint now |
| 3. Decide | `src/monitoring/retrain_trigger.py` | drift + new data = retrain urgent; new data only = retrain routine; drift only = alert only; neither = nothing |
| 4. Retrain | the model's `RETRAIN_COMMAND` | exams, gates, comparison with the champion; registers a **challenger** |
| 5. Approve | `src/models/promotion.py` | a person moves `champion`; also `reject`, `rollback`, `status`, `history` |
| Report | `src/monitoring/run_report.py` | fingerprints, what retraining did, version history, on the run's page |

Two rules built into step 3:

- **Drift alone never retrains.** Live traffic has no true answers, so there is nothing new to learn from.
- **One build per data version.** If a version was already built from the current data, the loop does not
  build another: `awaiting approval` (a challenger is waiting) or `already tried` (it was rejected or rolled
  back). A person can retry with `--force`, or reject with `--allow-rebuild`.

Step 4 runs on GitHub's machine for m1, m2, m3 only (`CI_RETRAIN_MODELS` in the workflow). Rain is
decided there but **not retrained there**, because rain training needs the full dataset and is too heavy
for that machine. Rain's retrain is run by its owner on a laptop, with the same trigger script.

## 2. What rain already has (nothing to do)

- `src/monitoring/models/rain.py`: monitored columns, grouped reference, scenarios, `MIN_ROWS = 1000`.
- Rain's drift check runs from the button and gives a real result (run #2: DRIFT, 8 of 8, 1,000 predictions).
- The "Model drift" alert e-mails both of us for rain too.
- `register_rain.py` already follows the challenger contract (commit 75f9cc6).
- `promotion.py` understands rain's `gates_passed = "9/9"` tag, so approve / reject / rollback work for rain.

## 3. What rain still needs

### R1. `current_data_fingerprint()` in `src/monitoring/models/rain.py`  (this is why rain says "unknown")

The decision table needs to know whether rain has data newer than its champion. For m1-m3 the loop reads
that from `dvc.lock`. Rain's data is built differently, so rain must say it itself. Add one function:

```python
def current_data_fingerprint():
    """The md5 of rain's training dataset AS IT IS NOW: the same quantity register_rain.py
    stores on a version as the tag `dataset_md5`. Return None if it cannot be determined."""
```

Requirements:

- It must return **exactly the value that `dataset_md5` would get** if rain were retrained today. The loop
  compares the two strings. Equal = no new data. Different = new data.
- It must work **on GitHub's machine without downloading the rain dataset**. Read the md5 from a small file
  that is in git (the dataset's `.dvc` file, or `dvc.lock`), do not hash the big file.
- When the 2026 extension is added and the dataset is rebuilt, the value must change.
- Never raise: return `None` if the file is missing. `None` is reported as "unknown" and is never treated as yes.

Check (reads only):

```bash
python3 src/monitoring/data_check.py --models rain
```

Today, with no new data built in: `rain: new data? no`. It must not say `unknown`.
After the 2026 data is built in: `new data? YES`.

### R2. Tags on the current champion (version 2)

```bash
python3 src/models/promotion.py status rain
```

Version 2 must show `gates_passed` (it does) and `dataset_md5`. If `dataset_md5` is missing, R1 has nothing
to compare with: set it once with `client.set_model_version_tag(...)`, no retraining needed. For the
dashboard's rain row also set `final_exam_skill_pct = 2.16` and `champion_model = lightgbm` on version 2
(the served package is the 1901-2025 refit, which has no test skill inside it).

### R3. One command that retrains AND registers the challenger

Today `RETRAIN_COMMAND` runs `run_retraining.py`, which stops before registering. For the loop, running

```bash
python3 src/monitoring/retrain_trigger.py --model rain            # on the laptop with the rain data
```

should end with a challenger in the registry. So `RETRAIN_COMMAND` should be the two steps in order:
`run_retraining.py ...` and then `register_rain.py --mode compare` (or whichever mode sets `challenger`).
If a gate fails, the command must exit non-zero and register nothing; the trigger then logs `failed` and
the champion keeps serving.

After it, this must be true (check with `promotion.py status rain`):

- alias `challenger` on the new version; `champion` unchanged
- tags: `gates_passed = "N/N"`, `promotion_status = pending_approval`, `compared_with_version`,
  `comparison_note`, `final_exam_skill_pct`, `champion_model`, `dataset_md5`
- optional, shown in the version history: `training_years`

### R4. Approve and deploy

```bash
python3 src/models/promotion.py approve rain --by Sharanya-0224
python3 src/models/promotion.py history rain
```

The live API changes only when CI deploys (it downloads `models:/rain_v2_3month_lgbm@champion`). Until the
Promote button exists (Sara's next piece), a push to `india-climate` triggers the deploy.

Rollback, if needed: `python3 src/models/promotion.py rollback rain --by Sharanya-0224 --reason "..."`.

## 4. For the live demo

One button press can show all four rows of the decision table. Suggested set-up for rain: normal traffic
(no drift) and the real 2026 data built in, so rain's row reads **retrain routine**. Rain's retrain itself
then runs on the laptop (R3) and produces version 4 as challenger, approved live.

## 5. Rules that keep the two halves working together

- Training and registration scripts never move `champion`. Only `promotion.py` does.
- Do not edit Sara's files: `src/monitoring/*.py` (except `models/rain.py`), `src/models/*`, `src/api/main.py`,
  `src/api/download_models.py`, `.github/workflows/*`, `monitoring/grafana/*`. Say what you need changed.
- Tests must never reach a real service. `tests/conftest.py` switches off Loki and the registry for every
  test; pass a stand-in client where a test needs an answer.
- `git add` files by name. Never `git add .`, never commit `.env`, tokens, `logs/` or `.DS_Store`.
- Do not run a broad `dvc commit` / `dvc push` on a laptop that lacks the other person's data: name the targets.
- After every push: `python3 -m pytest tests -q` must pass and the CI run must be green.

## 6. Open questions for rain

1. Model card says 10/10 gates, the registry tag says 9/9. Add the one-line note explaining the difference.
2. Which number should the dashboard show as rain's exam skill for future versions: the unseen-test skill of
   the evaluation model (as for version 2)? Keep it the same definition for every version.
3. Should `retrain_section` of the run report show rain's gates? If yes, write them after each retrain to
   `reports/registry/rain_v2_3month_lgbm_gates.csv` with the columns `gate,passed,threshold,detail`
   (same as m1-m3) and tell Sara; she adds rain to the report.

## 7. Common work that is open (not rain-specific)

| Work | State | Could be taken by |
|---|---|---|
| User-facing dashboard (the "awareness" front end), deployed | not started; technology not chosen | Sharanya, starting from the rain endpoint spec she offered to write (inputs, outputs with units, warning rules) |
| `docs/GOVERNANCE.md` | Sara drafts after the first approval and rollback are recorded | Sharanya reviews and fills the rain facts |
| Model cards for m1, m2, m3 | not started | Sara (rain's card is the template) |
| Promote button on GitHub (approve / reject / rollback + deploy) | next piece | Sara |
| Final report and PPT "Team No - Phase III" | not started | both; rain sections and the pipeline diagram can start now |
| Grafana: check the trial falls back to the free plan before the demo; invite the teacher | open | either |
| `main` is far behind `india-climate` | open; decide whether to merge before submission | both |
| Automatic data download (IMD / NOAA / OWID) | optional extra | whoever has time last |
