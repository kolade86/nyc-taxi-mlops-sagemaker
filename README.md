# NYC Taxi Demand Forecasting on AWS

A model that forecasts how many taxi trips will start in each New York City zone
in each hour, a day ahead. The whole machine-learning lifecycle (training,
testing, deployment and monitoring) runs automatically on AWS; a person only
approves which model goes live.

## What it does

- **Retrains when new data arrives.** Uploading a new month of trip data starts
  data processing and model training on its own.
- **Two quality gates.** A new model must beat a simple forecast ("same hour
  last week") by 5%, and must be no worse than the model already in production.
- **Approval-triggered deployment.** Approving a model in the registry deploys
  it; nothing goes live without that click.
- **Monitoring.** Hourly checks warn when incoming data changes (drift) and
  when forecasts get worse against actual trips; alerts arrive by email.
- **CI/CD with no stored keys.** GitHub Actions tests every change and reaches
  AWS through short-lived OIDC credentials.
- **Rebuilt from code every session.** The AWS sandbox is wiped after 8 hours,
  so everything is Terraform and rebuilds from scratch.

## Results

Tested on September 2026, trained on August ([evaluation](docs/results/2026-11-29-run3/evaluation.json)):

| Error measure | Model | Simple forecast (same hour last week) | Improvement |
|---|---|---|---|
| MAE: average trips off, per zone and hour | **4.65** | 5.14 | 9.5% lower |
| WAPE: total error as a share of all trips | **23.4%** | 25.9% | 9.5% lower |

- **Same result every time.** Three AWS runs in three different sandbox
  accounts gave identical metrics, matching a laptop run; later retrains on the
  same data matched them too ([run 1](docs/results/2026-11-28-run1/evaluation.json),
  [run 2](docs/results/2026-11-29-run2/evaluation.json),
  [run 3](docs/results/2026-11-29-run3/evaluation.json),
  [retrain](docs/results/2026-12-05-champion-challenger/2-v3-metadata.json)).
- **January drifted, accuracy held.** Winter traffic triggered the drift alarm,
  but the forecast error stayed within 1% of its tested level, so the
  model-quality alarm correctly stayed quiet
  ([drift](docs/results/2026-12-05-model-quality/4-january-drift.txt),
  [quality](docs/results/2026-12-05-model-quality/4-january-quality.txt)).
- **Weak and worse models were rejected.** A deliberately weak model failed the
  first gate; one that beat the simple forecast but was 2.74% worse than the
  production model failed the second
  ([pipeline runs](docs/results/2026-12-05-champion-challenger/1-all-three-runs.txt)).
- **New data retrained by itself.** In a fresh account, releasing a new month
  started processing and training with no manual step; the new model waited
  for my approval, and uploading the same month again started nothing
  ([flows](docs/results/2026-12-05-continuous-training/6-flows.txt),
  [approval](docs/results/2026-12-05-continuous-training/5-approve.txt),
  [duplicate ignored](docs/results/2026-12-05-continuous-training/6-router-log.txt)).

All results with their numbers: [docs/results.md](docs/results.md).

## Architecture

```mermaid
flowchart LR
  DATA[(New month of trip data, S3)] --> CT[Continuous training: process data, start training]
  CT --> PIPE[Pipeline: train, then two quality gates]
  PIPE -.-> MLF[Experiment tracking: MLflow]
  PIPE --> REG[Model registry]
  REG -->|I approve| EP[Live forecasting endpoint]
  EP --> MON[Hourly monitoring: drift and accuracy]
  MON --> MAIL[Email alerts]
  GH[GitHub Actions: tests, Terraform, no stored keys] --> PIPE
```

Every component, and how each works: [docs/architecture.md](docs/architecture.md).

## Key design decisions

- **Everything in Terraform:** a sandbox lasts 8 hours, so nothing may depend on an earlier session.
- **Input files pinned by checksum:** every session trains on identical data, so results are comparable across accounts.
- **Two gates, not one:** beating a naive forecast isn't enough if production already has a better model, and newer data doesn't automatically make a better one.
- **A person approves releases:** the pipeline proposes, a person decides, and approval itself triggers deployment.
- **Own monitoring instead of SageMaker Model Monitor:** AWS has closed Model Monitor to new customers, so drift and accuracy checks are small Lambda functions.

All decisions and why: [docs/architecture.md](docs/architecture.md#design-decisions-all).

## Problems I solved

- **SageMaker Model Monitor refused to run** ("not available to new customers"): replaced it with my own drift checks using the same method ([#11](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/11), [#12](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/12)).
- **Every CI login to AWS failed** because GitHub's OIDC identity now includes the owner and repository IDs: the AWS roles trust that exact identity ([#16](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/16)).
- **AWS delivered the same event twice**, starting two jobs at once: each job's result is written only if it doesn't already exist, so the second one stops ([#22](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/22)).
- **A recycled sandbox held another user's experiment tracker** that the pipeline could have written to: it now uses only resources this project created ([#8](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/8)).
- **The CI role lacked read permissions Terraform needed**: found by replaying Terraform's recorded AWS calls (CloudTrail) in the IAM policy simulator ([#15](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/15)).

Full list: [docs/problems-found.md](docs/problems-found.md).

## Limitations

- **One endpoint instance, no autoscaling.** Next: at least two instances across availability zones, scaling with traffic.
- **Busy hours are under-forecast.** On the busiest 1% of zone-hours the forecast is 57 trips low on average. Next: event, weather and holiday features.
- **The accuracy check can't tell which model version served a request** if a deployment happens mid-check. Next: record the version with each prediction.

All limitations: [docs/architecture.md](docs/architecture.md#limitations-all-and-what-id-do-next).

## Run it yourself

1. Start an AWS sandbox and create the infrastructure: `./terraform/bootstrap-backend.sh`, then `terraform apply`.
2. `python scripts/run_pipeline.py --no-start`, then `python scripts/ingest_data.py`: processing and training start by themselves.
3. `python scripts/approve_model.py` deploys the model. Step-by-step commands and demos: [docs/runbook.md](docs/runbook.md).

## Credits and tools

- **Data:** [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- **Tools:** AWS (SageMaker, Step Functions, Glue, Lambda, S3, EventBridge, CloudWatch), Terraform, XGBoost, MLflow, Python, GitHub Actions, Claude Code (pair programming).
- **Licence:** MIT, see [LICENSE](LICENSE).
