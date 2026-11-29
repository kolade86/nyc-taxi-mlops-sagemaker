# NYC Taxi Demand Forecasting on AWS SageMaker

An MLOps portfolio project: forecast taxi demand (trips per pickup zone per
hour) from the public NYC TLC trip records, with the whole pipeline on AWS:
Glue for data preparation, SageMaker for training, deployment and monitoring,
Terraform for infrastructure and GitHub Actions for CI/CD.

> **Work in progress.** In place: stage 1 (repository skeleton and Terraform
> base) and stage 2 (data ingestion and Glue ETL). No model yet.

## Data

Two consecutive months train the model; a month from a different season is
held out for the Model Monitor drift demo. They are listed in
[config/data.yaml](config/data.yaml), and the SHA-256, size and row count of
every file are pinned in [config/data-manifest.json](config/data-manifest.json),
so each session ingests exactly the same bytes.

| Month   | Role  |
|---------|-------|
| 2026-08 | train |
| 2026-09 | train |
| 2026-01 | drift |

The Glue job `zone_hourly` turns raw trips into one row per pickup zone per
hour (`zone_id`, `pickup_hour`, `trips`), with zero-trip hours filled in,
under `processed/zone_hourly/year=YYYY/month=M/`.

Note: zero-distance trips are dropped deliberately (about 3% of trips), and
raw uses `month=08` while processed uses `month=8` because the processed
partition column is an integer.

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
config/                  data sources and their pinned manifest
src/glue/                Glue ETL job (zone_hourly.py)
src/pipeline/            SageMaker pipeline (later stage)
scripts/                 ingest_data.py, check_processed.py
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
```

The repository variables used by CI are `AWS_ACCOUNT_ID`, `AWS_REGION` and
`PROJECT_NAME`. Only `AWS_ACCOUNT_ID` changes between sessions.

## CI

- **Terraform Checks** (pull requests touching `terraform/**`,
  `config/data.yaml` or `src/glue/**`): `terraform fmt -check`, `init -backend=false` and `validate` per module,
  and tflint with the AWS ruleset. No AWS credentials.

## Tests

```bash
pytest
```

## Known issues

- Glue (EMRFS) writes a `processed_$folder$` marker object at the bucket root next to `processed/`; the Glue role allows Put/Delete on that exact key only.
- On Windows, Python can pick up a different `terraform.exe` from `C:\Windows\System32` than your shell does; the scripts use the one on PATH, or set `TERRAFORM_BIN=/path/to/terraform` (or pass `--bucket`).

## License

MIT, see [LICENSE](LICENSE).
