# Architecture in detail

The [README](../README.md) has the short version. Monitoring methods and measurements are in
[monitoring.md](monitoring.md); commands are in [runbook.md](runbook.md).

## All components

```mermaid
flowchart LR
  TLC[NYC TLC trip files] -->|ingest_data.py / release_month.py, SHA-256 pinned| RAW[(S3 raw/)]
  RAW -->|Object Created| CTR[EventBridge + router Lambda: manifest months only, one flow per month]
  CTR --> SFN[Step Functions: continuous training]
  SFN -->|1. month + train months| GLUE[Glue job zone_hourly] --> PROC[(S3 processed/)]
  SFN -->|2. start, months by rule| PIPE
  PROC --> PIPE

  subgraph PIPE[SageMaker Pipeline]
    F[Features] --> T[Train XGBoost] --> E[Evaluate vs baseline and champion] --> G{Baseline gate} --> C{Champion gate}
  end
  E -.->|one run per execution| MLF[MLflow App]
  C -->|≥ 5% better than baseline, no worse than champion| REG[Model Registry: PendingManualApproval]
  REG -.->|latest Approved = champion| E
  REG -->|a person approves| EB[EventBridge rule] --> DL[Deploy Lambda] --> EP[SageMaker endpoint]
  EP -->|100% data capture| CAP[(S3 datacapture/)]
  EP -->|InService event| BL[Baseline Lambda] --> BASE[(S3 baseline/vN/)]
  SCH[EventBridge Scheduler, hourly] --> DRL[Drift Lambda]
  CAP --> DRL --> CW[CloudWatch metric + alarm] --> SNS[SNS email]
  BASE --> DRL
  PROC -->|build_ground_truth.py| GT[(S3 ground_truth/)]
  SCH --> QL[Quality Lambda]
  CAP --> QL
  GT --> QL --> CW
  DL -.->|errors| CW
  BL -.->|errors| CW
  SFN -.->|failures| CW

  subgraph GH[GitHub Actions, OIDC, one environment per role]
    PLAN[Terraform Plan] ~~~ RUN[Run Pipeline] ~~~ APPLY[Terraform Apply]
  end
  RUN -->|upsert and start| PIPE
```

## How each part works

| Area | What happens | Where |
|---|---|---|
| **Data** | Four months of NYC yellow-taxi trips (Jul, Aug, Sep; Jan held out for drift). Files are pinned by SHA-256, size and row count, so every session uses identical bytes. Glue filters bad trips and builds a zone × hour grid with zero-trip hours filled in. One rule picks a run's months: test on the newest (or just released) month, train on the month before. | [config/](../config/data.yaml), [src/glue/](../src/glue/zone_hourly.py) |
| **Continuous training** | Uploading a month to `raw/yellow/` starts it: EventBridge → a router Lambda (only months in the manifest, at the pinned size; one Step Functions execution per month, so a repeated upload starts nothing) → Step Functions runs Glue for the month and its train month, waits for any running pipeline, starts the pipeline with the computed months and records the outcome. Never approves or deploys; failures alarm. | [src/ct/](../src/ct/ct_router.py), [terraform/modules/ct/](../terraform/modules/ct/main.tf) |
| **Pipeline and gates** | Features use only data at least 24 h old (lags, 7-day mean). Built-in XGBoost with `count:poisson`. Evaluate scores the new model (challenger), the baseline and the champion (latest Approved version, found at run time) on the same test rows. Registered only if its MAE is ≥ 5% below the baseline **and** no worse than the champion's; a failed gate says which and by how much. | [src/pipeline/](../src/pipeline/pipeline.py) |
| **Tracking** | One MLflow run per pipeline execution: params, metrics, both gate outcomes, `evaluation.json`. The registered version carries `git_sha`, `mlflow_run_id` and the champion comparison. | [evaluate.py](../src/pipeline/evaluate.py) |
| **Deployment** | Approval is the trigger. EventBridge → Lambda → model, endpoint config (100% data capture) → endpoint. Idempotent, with errors alarmed. | [src/deploy/](../src/deploy/deploy_endpoint.py) |
| **Drift monitoring** | When the endpoint reaches InService, a Lambda traces the served version to its training run and builds its baseline (skipped if it exists; errors alarmed). An hourly Lambda compares captured requests with that baseline (KS distance minus a small-sample allowance, threshold 0.1), publishes CloudWatch metrics and JSON reports, and an alarm emails through SNS. | [src/monitoring/](../src/monitoring/drift_lambda.py), [docs/monitoring.md](monitoring.md) |
| **Model quality** | Each request carries an inference ID (`<zone>\|<hour>`) that data capture stores. An hourly Lambda joins predictions with the actual trips, computes MAE/RMSE/WAPE with the pipeline's own functions, and alarms if MAE is more than 1.25× the deployed version's evaluation MAE (needs 2,000 matched rows). | [quality_lambda.py](../src/monitoring/quality_lambda.py), [docs/monitoring.md](monitoring.md#model-quality-is-the-model-actually-worse) |
| **CI/CD** | PRs: checks, tests, `terraform test`, then a read-only plan in the job summary. Main: Run Pipeline (retrain on code changes; one execution at a time). Manual typed `apply`. No stored keys: OIDC, one role per GitHub environment. | [.github/workflows/](../.github/workflows/) |

245 pytest tests and 7 `terraform test` runs (mocked AWS) run on pull requests.

## Design decisions (all)

| Decision | Why |
|---|---|
| Everything in Terraform, state bucket per account, `use_lockfile` | A sandbox lasts 8 hours; nothing may depend on an earlier account; no DynamoDB needed |
| Data pinned by SHA-256 manifest | Identical inputs every session, so results are comparable across accounts |
| Built-in XGBoost, `count:poisson` | Targets are counts with 38–50% zeros; no custom container to maintain |
| Gate against "same hour last week" | A model must beat the obvious seasonal rule before anyone looks at it |
| Second gate: no worse than the champion (latest Approved version) | Beating a naive rule isn't enough if production already has a better model, and newer data doesn't automatically mean a better one: measured locally, a model trained on July scores MAE 4.5462 on September, better than the August retrain's 4.6486. A tie passes: a retrain on the same data reproduces the champion exactly (MAE 4.6486 in every run), and a person still approves |
| Approval triggers deployment | The pipeline proposes, a person decides; one action, with an audit trail |
| Continuous training in Step Functions, started by S3 events | Glue and the pipeline run for minutes, longer than a Lambda should wait; the execution graph shows every run. Executions are named after the month, so the same month can't start two runs |
| Drift baseline built on the endpoint's InService event | Fires after every create, update and rollback; the Lambda re-reads what is served and traces it to its training run, so the baseline can't belong to another version |
| Serverless MLflow App | MLflow tracking servers are blocked in the sandbox; Apps are allowed and need no start/stop |
| Own drift Lambda, pure Python | Model Monitor is closed to new customers; the same distance computed exactly from a 0.5 MB baseline |
| Quality alarm at MAE > 1.25× evaluation, from 2,000 matched rows | Measured on real data: unchanged traffic crosses 1.25 in 0.06% of 2,000-row samples; fewer rows are mostly noise |
| OIDC roles per GitHub environment, ID-qualified subjects | No keys; each role is usable by one workflow job of this repository only |
| Never auto-use resources I didn't create | Recycled sandbox accounts contain leftovers from previous users |

## Limitations (all) and what I'd do next

| Limitation | Next step |
|---|---|
| One ml.m5.large endpoint instance, no autoscaling | Two or more instances across AZs, target-tracking autoscaling on invocations per instance |
| Under-forecasts spikes: on the busiest 1% of zone-hours (≥ 272 trips) the forecast is 57 trips low on average; zone 161's busiest hours are 209 low | Event, weather and holiday features; a loss or quantile model that weights peaks; per-zone checks in the gate |
| The quality check can't tell which version served a request if a deployment happens mid-window | Record the version with each prediction (e.g. in the response or a custom attribute) |
| A PR that changes the CI roles' trust can't pass Plan until it's applied from the laptop | Apply trust changes first from the laptop, or keep a separate break-glass plan role |
| Studio in the sandbox runs as Pluralsight's role: it can list the project buckets but can't read objects | In a real account: own Studio domain and a read-only role for the project |
