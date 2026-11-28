# NYC Taxi Demand Forecasting on AWS SageMaker

An MLOps portfolio project: forecast taxi demand (trips per pickup zone per
hour) from the public NYC TLC trip records, with the whole pipeline on AWS:
Glue for data preparation, SageMaker for training, deployment and monitoring,
Terraform for infrastructure and GitHub Actions for CI/CD.

> **Work in progress.** Stage 1 (repository skeleton and Terraform base) is
> in place. There is no ML code yet.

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
src/glue/                Glue ETL jobs (later stage)
src/pipeline/            SageMaker pipeline (later stage)
scripts/                 helper scripts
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
cd terraform
./bootstrap-backend.sh

# 4. Create the infrastructure (from the laptop: this also creates the
#    OIDC role CI uses afterwards)
cd environments/dev
terraform apply

# 5. Point GitHub Actions at the new account
gh variable set AWS_ACCOUNT_ID --body "<account id printed above>"
```

The repository variables used by CI are `AWS_ACCOUNT_ID`, `AWS_REGION` and
`PROJECT_NAME`. Only `AWS_ACCOUNT_ID` changes between sessions.

## CI

- **Terraform Checks** (pull requests touching `terraform/**`):
  `terraform fmt -check`, `init -backend=false` and `validate` per module,
  and tflint with the AWS ruleset. No AWS credentials.

## License

MIT, see [LICENSE](LICENSE).
