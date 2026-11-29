# NYC Taxi Demand Forecasting on AWS SageMaker

An MLOps portfolio project: forecast taxi demand (trips per pickup zone per
hour) from the public NYC TLC trip records, with the whole pipeline on AWS:
Glue for data preparation, SageMaker for training, deployment and monitoring,
Terraform for infrastructure and GitHub Actions for CI/CD.

> **Work in progress.** In place: stage 1 (repository skeleton and Terraform
> base), stage 2 (data ingestion and Glue ETL) and stage 3 (SageMaker
> Pipeline with a quality gate). Not yet: deployment and monitoring.

## Data

One month trains the model, the next month tests it, and a month from a
different season is held out for the Model Monitor drift demo. They are listed in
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
   for the baseline "same hour last week" (`lag_168h`) -> `evaluation.json`.
4. **QualityGate**: register only if the model's MAE is at least
   `MinImprovement` (default 5%) below the baseline's; otherwise fail with
   both MAEs in the message.
5. **Register**: new version in the `<project>-dev-zone-demand` model package
   group (Terraform), `PendingManualApproval`, with `evaluation.json` as its
   model metrics and the git commit as `git_sha` metadata.

Local run on the real data (stage 2 Glue output, run inside the
`sagemaker-xgboost:3.2-0` container): model MAE 4.65 vs baseline 5.14
(9.5% better), WAPE 23.4% vs 25.9%.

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
config/                  data sources and their pinned manifest
src/glue/                Glue ETL job (zone_hourly.py)
src/pipeline/            SageMaker pipeline: pipeline.py, features.py, evaluate.py
scripts/                 ingest_data.py, check_processed.py, run_pipeline.py
tests/                   pytest
data/                    local data, never committed
docs/                    design notes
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
#    OIDC role CI uses afterwards, and uploads the Glue script)
terraform -chdir=terraform/environments/dev apply

# 5. Point GitHub Actions at the new account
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

# 10. Upload the step code, upsert the pipeline, run it and follow each step
#     (about 15-20 minutes; --dry-run prints the definition without AWS)
python scripts/run_pipeline.py --wait
#     Succeeded = a new model version is waiting for approval:
aws sagemaker list-model-packages \
  --model-package-group-name "$(terraform -chdir=terraform/environments/dev output -raw model_package_group_name)" \
  --query 'ModelPackageSummaryList[].{version:ModelPackageVersion,status:ModelApprovalStatus,created:CreationTime}' \
  --output table
#     Failed at QualityGateFailed = the model did not beat the baseline by
#     MinImprovement; the message shows both MAEs.
```

The repository variables used by CI are `AWS_ACCOUNT_ID`, `AWS_REGION` and
`PROJECT_NAME`. Only `AWS_ACCOUNT_ID` changes between sessions.

## CI

- **Terraform Checks** (pull requests touching `terraform/**`,
  `config/data.yaml` or `src/glue/**`): `terraform fmt -check`, `init -backend=false` and `validate` per module,
  and tflint with the AWS ruleset. No AWS credentials.
- **Python Tests** (pull requests touching `src/**`, `scripts/**`, `tests/**`
  or `requirements-dev.txt`): `pytest`. No AWS credentials.

## Tests

```bash
pytest
```

## Known issues

- Glue (EMRFS) writes a `processed_$folder$` marker object at the bucket root next to `processed/`; the Glue role allows Put/Delete on that exact key only.
- On Windows, Python can pick up a different `terraform.exe` from `C:\Windows\System32` than your shell does; the scripts use the one on PATH, or set `TERRAFORM_BIN=/path/to/terraform` (or pass `--bucket`).
- The pipeline's Register step always calls `CreateModelPackageGroup` (with tags) on the group Terraform already created; the SageMaker role allows Create/Describe/AddTags on that one group's ARN only.

## License

MIT, see [LICENSE](LICENSE).
