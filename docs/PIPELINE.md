# The MLOps pipeline, in pictures

Two diagrams. GitHub draws them from the text below, so they stay in step with the repo.

1. **The whole system**: where data, models, code, the live API and monitoring sit, and what flows between them.
2. **One run of the retraining loop**: the decisions, from "is there drift?" to "which version is live?".

On GitHub, every run of **Actions -> Weekly monitoring** shows the loop as a small flowchart of five
numbered jobs, and its page lists what each step found. **Actions -> Promote a model** does the same
for an approval, a rejection or a rollback.

## 1. The whole system

```mermaid
flowchart LR
  subgraph DATA["1 · Data (versioned with DVC)"]
    SRC["Sources: IMD temperature and rain,<br/>NOAA CO2, Nino 3.4 index,<br/>OWID / Global Carbon Budget"]
    READY["Model-ready data<br/>built by the DVC pipeline<br/>fingerprint (md5) in dvc.lock"]
    SRC --> READY
  end

  subgraph TRAIN["2 · Training and quality gates"]
    EXAMS["Training scripts<br/>walk-forward exams, champion rule,<br/>refit on all years"]
    GATES{"Quality gates<br/>+ not worse<br/>than champion"}
    EXAMS --> GATES
  end

  subgraph REG["3 · MLflow on DagsHub"]
    REGISTRY["Model Registry<br/>versions, tags, data fingerprint<br/>aliases: champion, challenger"]
  end

  subgraph CICD["4 · CI/CD (GitHub Actions)"]
    BUILD["Unit tests, download the champion,<br/>build Docker image, smoke test,<br/>publish to Docker Hub"]
  end

  subgraph SERVE["5 · Serving"]
    API["Live API on Render (FastAPI)<br/>4 models, input limits, what-if flags"]
    USERS["Users<br/>user-facing dashboard (planned)"]
    USERS --> API
  end

  subgraph MON["6 · Monitoring (Grafana Cloud)"]
    STORE["Loki: every prediction record<br/>Prometheus: /metrics every minute"]
    DASH["Grafana dashboard<br/>and alert rules (e-mail the team)"]
    STORE --> DASH
  end

  subgraph LOOP["7 · Retraining loop (Weekly monitoring: Mondays, or the button)"]
    S1["1 Drift check<br/>Evidently, 30% rule"]
    S2["2 New data check<br/>fingerprints"]
    S3{"3 Decide"}
    S4["4 Retrain<br/>exams, gates, comparison"]
    S1 --> S3
    S2 --> S3
    S3 -- "retrain" --> S4
  end

  subgraph HUMAN["8 · A person decides (Promote a model)"]
    APPROVE["approve, reject, roll back<br/>who, when and why are recorded"]
  end

  READY --> EXAMS
  GATES -- "all pass" --> REGISTRY
  REGISTRY -- "champion" --> BUILD
  BUILD -- "deploy" --> API
  API --> STORE
  STORE -- "live predictions" --> S1
  READY -. "training data" .-> S1
  READY -. "fingerprint now" .-> S2
  REGISTRY -. "champion's fingerprint" .-> S2
  S4 -- "registers a challenger" --> REGISTRY
  S3 -. "drift: alert" .-> DASH
  REGISTRY --> APPROVE
  APPROVE -- "moves the champion alias, then redeploys" --> BUILD
```

How to read it:

- **Everything shown runs today**, except the user-facing dashboard, which is planned and marked so.
- **Solid arrows** carry models, code or traffic. **Dotted arrows** are what the loop reads to make its checks.
- **The registry is the hinge.** Training puts versions in. The live API only ever takes the version labelled
  `champion`. Only a person moves that label.
- **Two things never happen automatically:** the champion never changes without a person, and a model is never
  registered if a quality gate fails.

## 2. One run of the retraining loop

```mermaid
flowchart TB
  START(["Monday 08:47, or Run workflow"]) --> D1 & D2
  D1["1 · Drift check<br/>last 1,000 live predictions vs training data"]
  D2["2 · New data check<br/>champion's data fingerprint vs data now"]
  D1 --> Q{"3 · Decide"}
  D2 --> Q
  Q -- "no drift, no new data" --> NOTHING["nothing"]
  Q -- "drift, no new data" --> ALERT["alert only<br/>e-mail the team · answers stay flagged<br/>(nothing new to learn from)"]
  Q -- "new data (with or without drift)" --> TRIED{"already built<br/>from this data?"}
  TRIED -- "yes" --> WAIT["awaiting approval / already tried<br/>not built again"]
  TRIED -- "no" --> R["4 · Retrain<br/>all recipes sit the exams · champion rule"]
  R --> G{"all quality gates pass,<br/>not worse than champion?"}
  G -- "no" --> KEEP["nothing registered<br/>the champion keeps serving"]
  G -- "yes" --> CH["registered as CHALLENGER<br/>the live API is unchanged"]
  NOTHING --> REP["5 · Run report on the run's page"]
  ALERT --> REP
  WAIT --> REP
  KEEP --> REP
  CH --> REP
  CH --> P{"A person decides<br/>(Promote a model)"}
  P -- "approve" --> DEP["champion moves · API rebuilt and deployed"]
  P -- "reject" --> REJ["stays in the registry, marked rejected, with the reason"]
  DEP --> V["live API asked which version it serves"]
  V --> RB{"problem later?"}
  RB -- "roll back" --> BACK["previous champion restored · API redeployed"]
```

The decision in step 3 is a fixed table:

| Drift? | New data? | Decision | Why |
|---|---|---|---|
| no | no | nothing | nothing changed |
| no | yes | retrain routine | there is something new to learn |
| yes | yes | retrain urgent | needed and possible |
| yes | no | alert only | live traffic has no true answers, so there is nothing to learn from |

## Where each step lives

| Step | Code | Shown on |
|---|---|---|
| Drift check | `src/monitoring/drift_check.py`, `weekly_monitor.py` | run page Step 1 · Grafana section 4 |
| New data check | `src/monitoring/data_check.py` | run page Step 2 |
| Decide | `src/monitoring/retrain_trigger.py` | run page Step 3 · Grafana section 5 |
| Retrain | `src/models/train_*.py`, `register_champions.py`, `champion_compare.py`, `src/quality/gates.py` | run page Step 4 · MLflow |
| Run report | `src/monitoring/run_report.py` | the run page itself |
| Approve / reject / roll back | `src/models/promotion.py`, `promotion_page.py` | Promote run page · registry tags |
| Deploy | `.github/workflows/ci.yml` | CI jobs of the Promote run |
| Confirm the live version | `src/models/check_live_version.py` | Promote run page Step 7 |
