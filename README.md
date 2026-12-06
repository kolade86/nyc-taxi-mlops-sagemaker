# NYC Taxi Demand Forecasting — AWS-native MLOps

I built an AWS-native MLOps system that forecasts NYC taxi trips per pickup
zone per hour, 24 hours ahead. Every stage is automated, gated, tracked and
monitored, and the whole system is rebuilt from code in a fresh AWS sandbox
account each session.

## Results at a glance

**The model.** Tested on September 2026: 187,200 zone-hours (260 zones ×
720 hours), trained on August.

| Metric | Model (XGBoost, `count:poisson`) | Baseline: same hour last week | Model vs baseline |
|---|---|---|---|
| MAE (trips per zone-hour) | **4.65** | 5.14 | 9.5% lower |
| RMSE | **15.07** | 16.41 | 8.2% lower |
| WAPE | **23.4%** | 25.9% | 9.5% lower |

**Same result everywhere.** The three AWS runs, in three different sandbox
accounts, produced identical metrics (MAE 4.6486, RMSE 15.0705, WAPE 0.2344),
matching the laptop run:

| Run | Where | Started by | Result |
|---|---|---|---|
| Laptop | `sagemaker-xgboost:3.2-0` container, locally ([#4](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/4)) | me | MAE 4.65 |
| [Run 1](docs/results/2026-11-28-run1/evaluation.json), 28 Nov | sandbox account 1 | `run_pipeline.py` from the laptop | registered v1 |
| [Run 2](docs/results/2026-11-29-run2/evaluation.json), 29 Nov | sandbox account 2 | `run_pipeline.py`, MLflow-tracked | registered v1 |
| [Run 3](docs/results/2026-11-29-run3/evaluation.json), 29 Nov | sandbox account 3 | GitHub Actions ([Run Pipeline #3](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/actions/runs/46307692782), manual dispatch) | registered v1 |

**Timing and drift:**

| | |
|---|---|
| Pipeline run (features → train → evaluate → gate → register) | about 10 min, measured twice: 10 min 9 s (run 2), 10 min 21 s (run 3) |
| Drift: 1,000 September requests | largest distance 0.046: no drift ([report](docs/results/2026-11-29-run2/drift-september.txt)) |
| Drift: 1,790 January requests | `rolling_mean_7d` 0.190 ≥ 0.1: **drift** ([report](docs/results/2026-11-29-run2/drift-january.txt)) |
| Alarm | OK → ALARM about 90 s after the check, email sent through SNS ([details](docs/monitoring.md)) |

**Added and proven live on 5 Dec 2026** (two sandbox accounts):

| Improvement | What happened | Evidence |
|---|---|---|
| Drift baseline follows the deployment | Approving v2 updated the endpoint; its InService event built v2's baseline (143,780 rows, 0.48 MB) in 4 s, with no manual step. A duplicate event a second later was skipped | [Lambda log](docs/results/2026-12-05-auto-baseline/part-b-lambda-log.txt) |
| Model quality against actual trips | 2,000 September requests: MAE 4.530 vs 4.649 at evaluation (0.975×). 2,000 January requests: MAE 4.606 (0.991×) while `rolling_mean_7d` drifted (0.201) and the drift alarm fired; the quality alarm stayed OK, because drift isn't always degradation | [quality](docs/results/2026-12-05-model-quality/4-january-quality.txt), [drift](docs/results/2026-12-05-model-quality/4-january-drift.txt), [alarms](docs/results/2026-12-05-model-quality/5-alarms.txt) |
| Champion-challenger gate | `MaxDepth=1`: rejected by the baseline gate (MAE 4.9579, 3.48% better than the baseline, 5% needed). `MaxDepth=3`: rejected by the champion gate (4.7758 vs champion v2's 4.6486, 2.74% worse). Normal retrain: a tie at 4.6486, registered as v3 with `champion_gate=tie` | [pipeline steps](docs/results/2026-12-05-champion-challenger/1-all-three-runs.txt), [v3 metadata](docs/results/2026-12-05-champion-challenger/2-v3-metadata.json) |
| Continuous training | Fresh account, no models. Uploading July, August and January started three flows by themselves; the run testing on August was rejected by the baseline gate (MAE 3.7732, 0.63% better). Releasing September started its flow, which trained on August and registered v1 for approval: MAE 4.6486, "champion gate not applied" (no champion yet). Uploading September again started nothing | [flows](docs/results/2026-12-05-continuous-training/6-flows.txt), [September run](docs/results/2026-12-05-continuous-training/4-month-2026-09-output.json), [v1 at approval](docs/results/2026-12-05-continuous-training/5-approve.txt), [duplicate ignored](docs/results/2026-12-05-continuous-training/6-router-log.txt) |

![Pipeline execution started from GitHub Actions: Features, Train, Evaluate, QualityGate, Register](docs/results/2026-11-29-run3/pipeline-graph.png)

## Architecture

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

## How it works

| Area | What happens | Where |
|---|---|---|
| **Data** | Four months of NYC yellow-taxi trips (Jul, Aug, Sep; Jan held out for drift). Files are pinned by SHA-256, size and row count, so every session uses identical bytes. Glue filters bad trips and builds a zone × hour grid with zero-trip hours filled in. One rule picks a run's months: test on the newest (or just released) month, train on the month before. | [config/](config/data.yaml), [src/glue/](src/glue/zone_hourly.py) |
| **Continuous training** | Uploading a month to `raw/yellow/` starts it: EventBridge → a router Lambda (only months in the manifest, at the pinned size; one Step Functions execution per month, so a repeated upload starts nothing) → Step Functions runs Glue for the month and its train month, waits for any running pipeline, starts the pipeline with the computed months and records the outcome. Never approves or deploys; failures alarm. | [src/ct/](src/ct/ct_router.py), [terraform/modules/ct/](terraform/modules/ct/main.tf) |
| **Pipeline and gates** | Features use only data at least 24 h old (lags, 7-day mean). Built-in XGBoost with `count:poisson`. Evaluate scores the new model (challenger), the baseline and the champion (latest Approved version, found at run time) on the same test rows. Registered only if its MAE is ≥ 5% below the baseline **and** no worse than the champion's; a failed gate says which and by how much. | [src/pipeline/](src/pipeline/pipeline.py) |
| **Tracking** | One MLflow run per pipeline execution: params, metrics, both gate outcomes, `evaluation.json`. The registered version carries `git_sha`, `mlflow_run_id` and the champion comparison. | [evaluate.py](src/pipeline/evaluate.py) |
| **Deployment** | Approval is the trigger. EventBridge → Lambda → model, endpoint config (100% data capture) → endpoint. Idempotent, with errors alarmed. | [src/deploy/](src/deploy/deploy_endpoint.py) |
| **Drift monitoring** | When the endpoint reaches InService, a Lambda traces the served version to its training run and builds its baseline (skipped if it exists; errors alarmed). An hourly Lambda compares captured requests with that baseline (KS distance minus a small-sample allowance, threshold 0.1), publishes CloudWatch metrics and JSON reports, and an alarm emails through SNS. | [src/monitoring/](src/monitoring/drift_lambda.py), [docs/monitoring.md](docs/monitoring.md) |
| **Model quality** | Each request carries an inference ID (`<zone>\|<hour>`) that data capture stores. An hourly Lambda joins predictions with the actual trips, computes MAE/RMSE/WAPE with the pipeline's own functions, and alarms if MAE is more than 1.25× the deployed version's evaluation MAE (needs 2,000 matched rows). | [quality_lambda.py](src/monitoring/quality_lambda.py), [docs/monitoring.md](docs/monitoring.md#model-quality-is-the-model-actually-worse) |
| **CI/CD** | PRs: checks, tests, `terraform test`, then a read-only plan in the job summary. Main: Run Pipeline (retrain on code changes; one execution at a time). Manual typed `apply`. No stored keys: OIDC, one role per GitHub environment. | [.github/workflows/](.github/workflows/) |

245 pytest tests and 7 `terraform test` runs (mocked AWS) run on pull requests.

## Design decisions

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

## Problems found and fixed

| Problem | Cause | Fix | PR |
|---|---|---|---|
| Glue job: AccessDenied on `processed_$folder$` | EMRFS writes folder marker objects at the bucket root | Allow Put/Delete on that exact key only | [#3](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/3) |
| `terraform output` failed from Python on Windows | `subprocess` found an old `terraform.exe` (1.7.5) in System32 before PATH | Resolve the binary like the shell, or `TERRAFORM_BIN` | [#3](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/3) |
| CreatePipeline rejected the definition | Integer/Float pipeline parameters passed into string-only hyperparameters | `.to_string()`, plus a test that checks every string field | [#5](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/5) |
| Register step: AccessDenied | Register calls `CreateModelPackageGroup` (with tags) even when the group exists | Allow it on that one group's ARN; rest of the path checked with CloudTrail and the IAM simulator | [#6](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/6) |
| Pipeline could have logged to someone else's MLflow App | A recycled sandbox contained an app left by a previous user | No automatic fallback: only the project's app, or one passed explicitly | [#8](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/8) |
| Model Monitor schedule refused | "This operation is in maintenance mode and is not available to new customers" | Own drift Lambda with the same distance, metrics, reports and alarm | [#11](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/11) → [#12](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/12) |
| Plan role couldn't be assumed by `workflow_run` | `workflow_run` jobs run in main's context, so the OIDC subject is never `pull_request` | Trust one GitHub environment per role | [#15](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/15) |
| Plan role missing read permissions | Provider 6.x calls `s3:ListTagsForResource`; two calls need `*` | Found by replaying Terraform's CloudTrail calls in the IAM simulator | [#15](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/15) |
| Every CI assume-role failed | GitHub's immutable subject includes owner and repo IDs (`repo:owner@id/repo@id:…`) | Trust the exact ID-qualified subjects; failure summary shows how to check `sub` in CloudTrail | [#16](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/16) |
| Drift alarm looked silent | Not a bug: the alarm fired 90 s after the check; its reason shows the period start, and the console showed local time | Regression test for metric timestamps, and docs on reading alarm times | [#13](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/13) |
| GitHub environment setup returned HTTP 400 | A bash `${…}` expansion closed early and left invalid JSON | Build the JSON in a variable | [#19](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/19) |
| SageMaker sent the endpoint's InService event twice; two baseline builds ran at once | Events can be delivered more than once | The baseline is written with an S3 conditional write; the second build logged "baseline written meanwhile" and stopped | [#22](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/22) |
| Quality check skipped September traffic: 1,999 matched rows, 2,000 needed | `send_traffic.py` printed a window ending at the last send; data capture stamped that request a moment later | The printed window ends 60 s after the last send | [#25](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/25) |
| Two pipeline executions ran for one commit, started 2 min 36 s apart and overlapping ([screenshot](docs/results/2026-12-05-auto-baseline/two-runs-one-commit.png)) | The GitHub concurrency group only queues jobs, and each job returns as soon as it has started the pipeline | `run_pipeline.py` refuses to start while an execution is running; the continuous-training flow waits for the pipeline to be free | [#28](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/28) |
| First apply of the continuous-training flow failed: `SCHEMA_VALIDATION_FAILED` | A Retry used `MaxIntervalSeconds` (and a `Comment`), which Step Functions doesn't accept; validate and mocked tests can't see it, AWS checks only on create | `MaxDelaySeconds`, plus a test that checks every field of the definition against the schema | [#28](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/28) |

## Limitations and what I'd do next

| Limitation | Next step |
|---|---|
| One ml.m5.large endpoint instance, no autoscaling | Two or more instances across AZs, target-tracking autoscaling on invocations per instance |
| Under-forecasts spikes: on the busiest 1% of zone-hours (≥ 272 trips) the forecast is 57 trips low on average; zone 161's busiest hours are 209 low | Event, weather and holiday features; a loss or quantile model that weights peaks; per-zone checks in the gate |
| The quality check can't tell which version served a request if a deployment happens mid-window | Record the version with each prediction (e.g. in the response or a custom attribute) |
| A PR that changes the CI roles' trust can't pass Plan until it's applied from the laptop | Apply trust changes first from the laptop, or keep a separate break-glass plan role |
| Studio in the sandbox runs as Pluralsight's role: it can list the project buckets but can't read objects | In a real account: own Studio domain and a read-only role for the project |

## Run it yourself

1. Start an AWS sandbox; `aws configure`.
2. `./terraform/bootstrap-backend.sh`, then `terraform apply` (from the laptop the first time: it creates the CI roles).
3. `gh variable set AWS_ACCOUNT_ID`.
4. `python scripts/run_pipeline.py --no-start` (creates the pipeline), then `python scripts/ingest_data.py`: continuous training processes each month and runs the pipeline by itself. Then `python scripts/build_ground_truth.py`.
5. `python scripts/approve_model.py`: approval deploys the endpoint, and its drift baseline is built automatically once it's InService. Then the drift and model-quality demos.

Detailed commands, the continuous-training, drift and model-quality demos, CI/CD setup and Studio are in
[docs/runbook.md](docs/runbook.md).

## Credits and tools

- **Data:** [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- **Tools:** Terraform 1.16 (AWS provider 6.74), AWS (S3, Glue, SageMaker, EventBridge, Lambda, Step Functions, CloudWatch, SNS), SageMaker Python SDK 3.30, XGBoost 3.2, MLflow 3.16, Python 3.12, pandas, pyarrow, pytest, tflint, GitHub Actions, Claude Code (pair programming).
- **Licence:** MIT, see [LICENSE](LICENSE).
