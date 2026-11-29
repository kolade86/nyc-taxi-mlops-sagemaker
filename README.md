# NYC Taxi Demand Forecasting on AWS SageMaker

An MLOps portfolio project: forecast taxi demand (trips per pickup zone per
hour) from the public NYC TLC trip records, with the whole pipeline on AWS:
Glue for data preparation, SageMaker for training, deployment and monitoring,
Terraform for infrastructure and GitHub Actions for CI/CD.

> **Work in progress.** In place: stage 1 (repository skeleton and Terraform
> base), stage 2 (data ingestion and Glue ETL), stage 3 (SageMaker
> Pipeline with a quality gate), stage 4 (MLflow tracking), stage 5
> (approval-triggered deployment) and stage 6 (drift monitoring with a
> drift demo).

## Data

One month trains the model, the next month tests it, and a month from a
different season is held out for the drift demo. They are listed in
[config/data.yaml](config/data.yaml), and the SHA-256, size and row count of
every file are pinned in [config/data-manifest.json](config/data-manifest.json),
so each session ingests exactly the same bytes.

| Month   | Role  |
|---------|-------|
| 2026-08 | train |
| 2026-09 | test  |
| 2026-01 | drift |

The Glue job `zone_hourly` turns raw trips into one row per pickup zone per
hour (`zone_id`, `pickup_hour`, `trips`), with zero-trip hours filled in,
under `processed/zone_hourly/year=YYYY/month=M/`.

Note: zero-distance trips are dropped deliberately (about 3% of trips), and
raw uses `month=08` while processed uses `month=8` because the processed
partition column is an integer.

## Pipeline

A SageMaker Pipeline (SDK v3, defined in
[src/pipeline/pipeline.py](src/pipeline/pipeline.py)) forecasts trips per
zone **24 hours ahead**:

1. **Features** (processing, [features.py](src/pipeline/features.py)): loads
   the train and test months, adds `hour_of_day`, `day_of_week`,
   `is_weekend`, `PULocationID`, `lag_24h`, `lag_168h` and
   `rolling_mean_7d` (7-day mean ending 24 h before the target), drops the
   first ~8 days (no lag history), then splits: train, validation (last 7
   days of the train month), test.
2. **Train**: built-in XGBoost 3.2-0, `count:poisson`, early stopping on
   validation MAE. `NumRound`, `MaxDepth` and `Eta` are pipeline parameters.
3. **Evaluate** (processing, [evaluate.py](src/pipeline/evaluate.py), same
   XGBoost image): MAE, RMSE and WAPE on the test month for the model and
   for the baseline "same hour last week" (`lag_168h`) -> `evaluation.json`,
   and one MLflow run for the execution (see below).
4. **QualityGate**: register only if the model's MAE is at least
   `MinImprovement` (default 5%) below the baseline's; otherwise fail with
   both MAEs in the message.
5. **Register**: new version in the `<project>-dev-zone-demand` model package
   group (Terraform), `PendingManualApproval`, with that execution's
   `evaluation.json` as its model metrics, and `git_sha` and `mlflow_run_id`
   as metadata.

Every execution writes its features, model and `evaluation.json` under its
own prefix, `s3://<artifacts>/pipeline/<pipeline>/<execution id>/`, so runs
never overwrite each other.

Local run on the real data (stage 2 Glue output, run inside the
`sagemaker-xgboost:3.2-0` container): model MAE 4.65 vs baseline 5.14
(9.5% better), WAPE 23.4% vs 25.9%.

## MLflow

Experiment tracking uses a **SageMaker serverless MLflow App**,
`<project>-dev-mlflow`, created by Terraform each session
([modules/mlflow](terraform/modules/mlflow/main.tf)). It's serverless, so
there's nothing to start or stop, and its artifacts go to
`s3://<artifacts bucket>/mlflow/`. (The sandbox blocks MLflow *tracking
servers*, but allows Apps.)

The Evaluate step logs **one run per pipeline execution**:

| | |
|---|---|
| Experiment | the pipeline name, `<project>-dev-zone-demand` |
| Run name | the pipeline execution ID |
| Parameters | hyperparameters, `train_month`, `test_month`, `git_sha`, `gate_min_improvement` |
| Metrics | `model_*` and `baseline_*` MAE / RMSE / WAPE, `improvement_mae`, `improvement_wape`, `gate_min_improvement`, `gate_passed` (1/0) |
| Tags | `quality_gate` (passed/failed), `pipeline_execution_id`, `git_sha` |
| Artifact | `evaluation.json` |

The run ID is written into `evaluation.json` and onto the registered model
version as `mlflow_run_id`, so a version in the Model Registry leads straight
back to its run.

Tracking is **best effort**. If MLflow can't be installed in the job or
reached, Evaluate prints a warning, records `"run_id": "none"` with the reason
in `evaluation.json`, and the pipeline carries on.

**Open the MLflow UI:** SageMaker Studio > **Applications** > **MLflow** >
`<project>-dev-mlflow` > **Open**. Or, from the laptop:

```bash
aws sagemaker create-presigned-mlflow-app-url \
  --arn "$(terraform -chdir=terraform/environments/dev output -raw mlflow_app_arn)" \
  --query AuthorizedUrl --output text
```

**Only the project's app is used automatically.** `run_pipeline.py` reads it
from `terraform output mlflow_app_arn`. If it's missing or not ready, the
script stops before uploading or upserting anything and tells you why. It
never picks another app on its own: a recycled sandbox account can contain
MLflow Apps left by previous users, and the pipeline must not write to apps
we didn't create. Your options then:

```bash
# fix it: rerun apply, then run_pipeline.py again
terraform -chdir=terraform/environments/dev apply

# or run this execution with tracking disabled
python scripts/run_pipeline.py --wait --no-mlflow

# or log to an app you choose explicitly; the pipeline role must be allowed first
terraform -chdir=terraform/environments/dev apply -var mlflow_fallback_app_arn=<ARN>
python scripts/run_pipeline.py --wait --mlflow-arn <ARN>
```

## Deployment

Approving a model version **is** the deployment trigger. Nothing is deployed
until a person approves it.

```
approve_model.py ──► Model Registry: version N -> Approved
                         │  (SageMaker emits "Model Package State Change")
                         ▼
                     EventBridge rule (this group, Approved only)
                         ▼
                     Lambda <project>-dev-deploy-endpoint   (src/deploy/deploy_endpoint.py)
                         ├─ re-reads version N: really Approved, our group?
                         ├─ already serving N? -> nothing to do
                         ├─ model          <endpoint>-vN
                         ├─ endpoint config <endpoint>-vN-<UTC time>: ml.m5.large x1,
                         │                  data capture 100% in+out -> s3://<artifacts>/datacapture/
                         └─ create endpoint <project>-dev-zone-demand, or update it to the new config
```

- **Idempotent:** a repeated event for the version already deployed changes
  nothing, and every decision is a JSON log line in
  `/aws/lambda/<project>-dev-deploy-endpoint`.
- **Retries and alerts:** if the Lambda fails (for example the endpoint is still updating
  from a previous approval), it's retried. A CloudWatch alarm on Lambda
  errors emails the `<project>-dev-alerts` SNS topic, which the stage 6 drift
  alarm reuses.
- **Data capture** is on from the first deployment, so stage 6 has real traffic
  to compare against the training data.
- **Updates:** an endpoint update switches traffic to the new version without downtime.
- **Not in Terraform:** the endpoint, its configs and models are created by the Lambda, so
  `terraform destroy` doesn't remove them. `scripts/delete_endpoint.py`
  does, touching only names with this project's prefix.

`alert_email` has no default. Put it in `terraform/environments/dev/terraform.tfvars`
(Git-ignored; see `terraform.tfvars.example`) and click the confirmation
link AWS emails after the first apply.

## Monitoring

Every hour a **drift check** asks whether the requests reaching the endpoint
still look like the data the model was trained on. **Data drift** is when they
stop doing so: same features, different distribution. The model may then get
worse before anyone sees it in error numbers (true trip counts arrive later).

**Built ourselves, not with Model Monitor.** SageMaker Model Monitor is closed
to new customers. In the sandbox, `CreateDataQualityJobDefinition` fails with
*"This operation is in maintenance mode and is not available to new
customers."* So, as AWS recommends, we use managed services plus our own drift
logic. The method is the one Model Monitor used. Details, numbers and design
reasons are in [docs/monitoring.md](docs/monitoring.md).

| Piece | What it is |
|---|---|
| Baseline | `scripts/setup_drift_baseline.py`: per feature, the exact distribution (CDF) of the deployed version's training rows → `s3://<artifacts>/monitoring/baseline/v<N>/baseline.json` (0.5 MB) |
| Drift check | Lambda `<project>-dev-drift-check` ([src/monitoring](src/monitoring/drift_lambda.py)): reads the last hour of captured requests, compares each feature with the baseline, publishes CloudWatch metrics (`<project>/drift`: `FeatureDrift`, `MaxFeatureDrift`, `RowsAnalysed`) and writes a JSON report to `monitoring/reports/` |
| Schedule | EventBridge Scheduler, hourly at 5 past (capture files land a few minutes late) |
| Alarm | `MaxFeatureDrift >= 0.1` → `<project>-dev-alerts` topic → email |
| On demand | `scripts/run_drift_check.py` runs the same Lambda for any window and explains the report |

**The distance.** For each feature, take the cumulative distribution in the
captured requests and in the training data, and measure the largest gap
between the two curves (Kolmogorov–Smirnov). Then subtract a small-sample
allowance, 1.8·√((n+m)/(n·m)), so a few hundred noisy requests aren't mistaken
for drift. 0.1 or more is drift. Windows with fewer than 500 rows are skipped.

**Expected:**
- **September traffic:** no drift (largest distance 0.046).
- **January traffic** (winter, held out): drift on `rolling_mean_7d` (about
  0.20 with 2,000 requests). The lag features move too (about 0.08), but stay
  under 0.1 unless about 5,000 January requests land in one window.

### Drift demo

Run these with the endpoint InService (README steps 12–13). Everything is
already deployed by `terraform apply`.

| Step | Command | Takes |
|---|---|---|
| 1. Baseline for the deployed version | `python scripts/setup_drift_baseline.py` | under a minute |
| 2. Normal traffic | `python scripts/send_traffic.py --month 2026-09 --rows 1000` | ~3.5 min at 5 req/s |
| 3. Drift check: no drift | the `run_drift_check.py --start … --end …` command step 2 prints, after ~3 min | seconds |
| 4. Drift traffic | `python scripts/send_traffic.py --month 2026-01 --rows 2000` | ~7 min |
| 5. Drift check: drift on `rolling_mean_7d` | the command step 4 prints, after ~3 min | seconds |
| 6. Alarm email | `<endpoint>-feature-drift` → alerts topic | within ~5–10 min of step 5 |

About 25 minutes in total.
- **Windows:** `send_traffic.py` prints the exact window of the requests it
  sent, so each check covers its own batch and nothing else.
- **Wait about 3 minutes** after the traffic finishes: the endpoint writes
  capture files a few minutes after the requests.
- **Hourly checks:** the scheduled check also runs at 5 past each hour, on the
  previous hour (which may mix both batches; see docs).
- **Earlier reports:** `python scripts/run_drift_check.py --list 5` shows the
  latest reports, hourly and manual.
- **Busy zone at rush hour:**
  `python scripts/invoke_endpoint.py --zone 161 --start "2026-09-15 07:00" --rows 6`
  (161 = Midtown Center).

## SageMaker Studio (viewing only)

Studio is a way to **look at** what the project created: pipeline executions,
registered model versions and their metrics, MLflow runs, and the endpoint.
Nothing in the workflow uses it:
- approving stays `scripts/approve_model.py`;
- infrastructure stays Terraform and pull requests.

It isn't in Terraform. The sandbox creates its own Studio domain each session
(`Test-SageMaker-Studio-Domain`, user profile `CloudUser`), and creating our
own is denied (`sagemaker:CreateDomain` is blocked by a service control
policy, and the account has no default VPC). Open the sandbox's domain:

```bash
DOMAIN_ID=$(aws sagemaker list-domains \
  --query "Domains[?DomainName=='Test-SageMaker-Studio-Domain' && Status=='InService'].DomainId | [0]" --output text)
aws sagemaker create-presigned-domain-url --domain-id "${DOMAIN_ID}" --user-profile-name CloudUser \
  --expires-in-seconds 300 --session-expiration-duration-in-seconds 43200 --query AuthorizedUrl --output text
```

Open the URL within 5 minutes, and don't share it: it signs you in.
- **Studio's role isn't ours:** it runs with the sandbox's execution role, so
  keep it to viewing.
- **Don't start apps:** notebook or JupyterLab apps cost money until stopped.
- **Deleting a domain:** if you ever need to delete one elsewhere, its apps,
  spaces and user profiles must be deleted first, in that order.

Details, what to look at where, and the deletion commands are in
[docs/runbook.md](docs/runbook.md).

## Sandbox constraints

Everything runs in a throwaway Pluralsight AWS sandbox that lasts at most
8 hours and is then wiped. So:

- everything rebuilds from code at the start of each session;
- nothing account-specific is hardcoded: Terraform looks up the account ID
  with `aws_caller_identity`, and bucket names include it;
- GitHub Actions authenticates with OIDC; no AWS keys are stored anywhere.

## Layout

```
terraform/
  bootstrap-backend.sh   creates the state bucket, writes backend.hcl, runs init
  environments/dev/      root module
  modules/storage/       data bucket (raw/, processed/) and artifacts bucket
  modules/iam/           SageMaker and Glue roles, GitHub OIDC role
  modules/glue/          zone_hourly Glue job and its script upload
  modules/registry/      SageMaker model package group
  modules/mlflow/        SageMaker serverless MLflow App
  modules/deploy/        approval rule, deployment Lambda, alerts topic and alarm
  modules/monitoring/    drift-check Lambda, hourly schedule, drift alarm (+ terraform test)
config/                  data sources and their pinned manifest
src/glue/                Glue ETL job (zone_hourly.py)
src/pipeline/            SageMaker pipeline: pipeline.py, features.py, evaluate.py
src/deploy/              deployment Lambda (deploy_endpoint.py)
src/monitoring/          drift distance (drift.py) and drift-check Lambda (drift_lambda.py)
scripts/                 ingest_data.py, check_processed.py, run_pipeline.py,
                         approve_model.py, watch_endpoint.py, invoke_endpoint.py,
                         delete_endpoint.py, drift_analysis.py, setup_drift_baseline.py,
                         send_traffic.py, run_drift_check.py
tests/                   pytest
data/                    local data, never committed
docs/                    monitoring.md (drift analysis), runbook.md (operations: Studio), results/
.github/workflows/       CI
```

## Per-session start-up

Each new sandbox is a new AWS account, so repeat these steps every session:

```bash
# 1. Credentials for the new sandbox
aws configure

# 2. Confirm which account you are in
aws sts get-caller-identity

# 3. State bucket, backend.hcl and terraform init (asks you to confirm the account)
./terraform/bootstrap-backend.sh

# 4. Create the infrastructure (from the laptop: this also creates the
#    OIDC role CI uses afterwards, uploads the Glue script, creates the
#    MLflow App, which can take several minutes, and the deployment rule).
#    Needs alert_email in terraform/environments/dev/terraform.tfvars
#    (first time: cp terraform.tfvars.example terraform.tfvars and edit it).
#    Then confirm the subscription email AWS sends.
terraform -chdir=terraform/environments/dev apply

# 5. Point GitHub Actions at the new account (CI/CD assumes roles there;
#    after this, Terraform Plan/Apply and Run Pipeline work from GitHub)
gh variable set AWS_ACCOUNT_ID --body "<account id printed above>"

# 6. Python environment (first time on this laptop only)
python -m venv .venv
source .venv/Scripts/activate        # Git Bash; .venv/bin/activate elsewhere
pip install -r requirements-dev.txt

# 7. Download (only if not already in data/), verify against the manifest,
#    upload to raw/. Add --dry-run to see the plan without touching AWS.
python scripts/ingest_data.py

# 8. Run the Glue job (a few minutes) and wait for SUCCEEDED
JOB=$(terraform -chdir=terraform/environments/dev output -raw glue_zone_hourly_job_name)
RUN_ID=$(aws glue start-job-run --job-name "$JOB" --query JobRunId --output text)
aws glue get-job-run --job-name "$JOB" --run-id "$RUN_ID" \
  --query 'JobRun.{state:JobRunState,seconds:ExecutionTime,error:ErrorMessage}' \
  --output table
#    Repeat get-job-run until state is SUCCEEDED. The per-filter row counts
#    are in the run's output log (Glue console > job > Runs > Output logs).
#    To reprocess specific months only:
#    aws glue start-job-run --job-name "$JOB" --arguments '{"--months":"2026-01"}'

# 9. Check the processed data
python scripts/check_processed.py

# 10. Check the MLflow App is ready (Created). run_pipeline.py checks too,
#     and stops if it isn't (see MLflow above for the options).
aws sagemaker describe-mlflow-app \
  --arn "$(terraform -chdir=terraform/environments/dev output -raw mlflow_app_arn)" \
  --query '{name:Name,status:Status,mlflow:MlflowVersion}' --output table

# 11. Upload the step code, upsert the pipeline, run it and follow each step
#     (about 15-20 minutes; --dry-run prints the definition without AWS).
#     Passes the project's MLflow App ARN in. --no-mlflow disables tracking;
#     --mlflow-arn ARN uses an app you choose (see MLflow above).
python scripts/run_pipeline.py --wait
#     Succeeded = a new model version is waiting for approval:
aws sagemaker list-model-packages \
  --model-package-group-name "$(terraform -chdir=terraform/environments/dev output -raw model_package_group_name)" \
  --query 'ModelPackageSummaryList[].{version:ModelPackageVersion,status:ModelApprovalStatus,created:CreationTime}' \
  --output table
#     Failed at QualityGateFailed = the model did not beat the baseline by
#     MinImprovement; the message shows both MAEs.
#     Either way, the run is in MLflow (experiment = pipeline name).

# 12. Review and approve the newest pending version. Shows the gate metrics,
#     git SHA and MLflow run ID, then asks; approval triggers deployment.
python scripts/approve_model.py

# 13. Follow the deployment until the endpoint serves that version
#     (first deployment about 5-10 minutes)
python scripts/watch_endpoint.py --version <N printed by approve_model.py>

# 14. Send September test rows and compare predictions with actual trips
#     (each call is captured under s3://<artifacts>/datacapture/)
python scripts/invoke_endpoint.py --rows 10

# 15. Drift monitoring: baseline for the deployed version (the hourly check is
#     already scheduled by Terraform), then the drift demo (see Monitoring)
python scripts/setup_drift_baseline.py

# Before the session ends (optional, the sandbox is wiped anyway): delete the
# endpoint, its configs and models (Terraform doesn't own them)
python scripts/delete_endpoint.py
```

The repository variables used by CI are `AWS_ACCOUNT_ID`, `AWS_REGION` and
`PROJECT_NAME`. Only `AWS_ACCOUNT_ID` changes between sessions.

## CI/CD

GitHub Actions reaches AWS over **OIDC**: no access keys are stored anywhere.
Each workflow job declares a GitHub **environment**, and each AWS role
trusts exactly one environment of this repository.

```
 pull request ──► Terraform Checks ──(success, same repo)──► Terraform Plan
 (terraform/**)   fmt, validate,        workflow_run          env terraform-plan
                  tflint, tests                               role <project>-github-actions (read-only)
                  (no AWS)                                    plan → job summary, never an artifact

 merge to main ──────────────────────────────────────────────► Run Pipeline
 (src/pipeline/**, config/**,                                  env pipeline
  scripts/run_pipeline.py) or manual                           role <project>-github-pipeline
                                                               upload code, upsert, start (commit SHA)
                                                                   │
                                SageMaker: features → train → evaluate → quality gate
                                                                   │ passes
                                                    model version: PendingManualApproval
                                                                   │
                                    a person: scripts/approve_model.py  (the human gate)
                                                                   │ Approved
                                    EventBridge → deploy Lambda → endpoint (stage 5)

 manual, type "apply" ───────────────────────────────────────► Terraform Apply
 (from main)                                                   env terraform-apply (+ required reviewer)
                                                               role <project>-github-apply
                                                               fresh plan from main → apply that plan
```

| Workflow | Trigger | GitHub environment | AWS role | Can do |
|---|---|---|---|---|
| Terraform Checks | PR touching `terraform/**` etc. | – | none | static checks, `terraform test` |
| Python Tests | PR touching `src/**`, `scripts/**`, `tests/**` | – | none | pytest |
| **Terraform Plan** | after Checks succeed on a same-repo PR | `terraform-plan` | `<project>-github-actions` | read state, lock, read every managed resource |
| **Run Pipeline** | push to main (pipeline code/config) or manual | `pipeline` | `<project>-github-pipeline` | read Terraform outputs, upload step code, upsert/start **this** pipeline as the SageMaker execution role |
| **Terraform Apply** | manual, typed `apply`, main only | `terraform-apply` | `<project>-github-apply` | change this project's resources (names `<project>-*`) |

**Why environments.** The plan runs via `workflow_run`, which GitHub executes
in the default branch's context: its OIDC subject would be `…:ref:refs/heads/main`
for every such job, never `…:pull_request`. With `environment: X`, the subject
names the environment, so each role is tied to one workflow job.
`scripts/setup_github_environments.sh` (one time, GitHub only) restricts all
three environments to `main` and makes every apply wait for your approval.
GitHub enforces those rules, so a workflow added on another branch can't use
the roles.

**The exact subjects.** This repository uses GitHub's *immutable* OIDC
subject, which includes the owner and repository IDs:

```
repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:environment:terraform-plan
repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:environment:pipeline
repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:environment:terraform-apply
```

Each role trusts exactly one of these (`StringEquals`, no wildcards).
- **Where they come from:** the IDs are the Terraform variables
  `github_owner_id` and `github_repo_id` (from
  `gh api repos/kolade86/nyc-taxi-mlops-sagemaker --jq '.owner.id, .id'`).
- **Seeing them:** `terraform output github_oidc_subjects`.
- **Why IDs and not just names:** a name can be released and taken by someone
  else, but IDs are never reassigned. So a repository that later gets this
  name, but isn't this repository, is not trusted.

**One-time GitHub setup:**

```bash
gh secret set ALERT_EMAIL                  # alert_email for plan/apply (sensitive, not in plan output)
./scripts/setup_github_environments.sh     # environments: main only, apply needs your approval
```

**Each new sandbox:**
- The first `terraform apply` still runs from the laptop, because it creates
  the OIDC provider and these roles.
- Then `gh variable set AWS_ACCOUNT_ID`.
- If you forget, every workflow stops at the assume-role step with:
  **"AWS_ACCOUNT_ID may be from an expired sandbox"**, plus the steps to fix it.

## Tests

```bash
pytest
```

## Known issues

- Glue (EMRFS) writes a `processed_$folder$` marker object at the bucket root next to `processed/`; the Glue role allows Put/Delete on that exact key only.
- On Windows, Python can pick up a different `terraform.exe` from `C:\Windows\System32` than your shell does; the scripts use the one on PATH, or set `TERRAFORM_BIN=/path/to/terraform` (or pass `--bucket`).
- The pipeline's Register step always calls `CreateModelPackageGroup` (with tags) on the group Terraform already created; the SageMaker role allows Create/Describe/AddTags on that one group's ARN only.
- GitHub OIDC subjects for this repository include the owner and repo IDs (`repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:…`, GitHub's immutable subject format for repositories created after 15 July 2026); trust policies that use the name-only form (`repo:kolade86/nyc-taxi-mlops-sagemaker:…`) never match. If an assume-role fails, the workflow summary shows the CloudTrail command to see the `sub` AWS received.
- SageMaker Model Monitor is closed to new customers (`CreateDataQualityJobDefinition`: "This operation is in maintenance mode and is not available to new customers."); drift monitoring is our own Lambda instead (see Monitoring).

## License

MIT, see [LICENSE](LICENSE).
