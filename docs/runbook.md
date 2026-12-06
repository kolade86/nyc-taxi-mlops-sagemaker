# Runbook

How to run the project in a Pluralsight AWS sandbox, step by step. The
[README](../README.md) gives the overview; the drift and model-quality
analysis is in [monitoring.md](monitoring.md).

Contents:
1. Per-session start-up
2. Pipeline and MLflow
3. Deployment
4. Continuous training (and its demo)
5. Drift demo
6. Model-quality demo
7. CI/CD setup
8. SageMaker Studio (viewing only)
9. Known issues

Each sandbox lasts at most 8 hours and is a new AWS account. Nothing
account-specific is hardcoded: Terraform looks up the account ID with
`aws_caller_identity`, and bucket names include it.

## Per-session start-up

```bash
# 1. Credentials for the new sandbox, and confirm the account
aws configure
aws sts get-caller-identity

# 2. State bucket, backend.hcl and terraform init (asks you to confirm the account)
./terraform/bootstrap-backend.sh

# 3. Create the infrastructure, from the laptop: this also creates the GitHub
#    OIDC provider and CI roles, uploads the Glue script, creates the MLflow
#    App (several minutes) and the deployment and drift resources.
#    Needs alert_email in terraform/environments/dev/terraform.tfvars
#    (first time: cp terraform.tfvars.example terraform.tfvars and edit it).
#    Then confirm the subscription email AWS sends.
terraform -chdir=terraform/environments/dev apply

# 4. Point GitHub Actions at the new account
gh variable set AWS_ACCOUNT_ID --body "<account id printed above>"

# 5. Python environment (first time on this laptop only)
python -m venv .venv
source .venv/Scripts/activate        # Git Bash; .venv/bin/activate elsewhere
pip install -r requirements-dev.txt

# 6. Create the pipeline (upload the step code, upsert the definition, no
#    execution): continuous training starts this definition when data lands
python scripts/run_pipeline.py --no-start

# 7. Download (only if not already in data/), verify against the manifest,
#    upload to raw/. Each month uploaded starts the continuous-training flow
#    (see "Continuous training"), so Glue and the pipeline run by themselves:
#      month-2026-07, month-2026-01  processed only
#      month-2026-08                 train 07, test 08: rejected by the
#                                    baseline gate (0.63% better, 5% needed)
#      month-2026-09                 train 08, test 09: registered (MAE 4.6486)
#    --hold-back 2026-07 skips the July-trained run (and saves ~15 min).
python scripts/ingest_data.py
SFN=$(terraform -chdir=terraform/environments/dev output -raw ct_state_machine_arn)
aws stepfunctions list-executions --state-machine-arn "$SFN" \
  --query 'executions[].{name:name,status:status,started:startDate}' --output table
#    Repeat until all are SUCCEEDED (Glue runs one at a time, pipelines one
#    at a time: about 35 min). Reprocess a month by hand if ever needed:
#    aws glue start-job-run --job-name "$(terraform -chdir=terraform/environments/dev output -raw glue_zone_hourly_job_name)" --arguments '{"--months":"2026-01"}'

# 8. Check the processed data, then build the model-quality ground truth
#    (actual trips per zone-hour for every month, from the processed data,
#    to s3://<artifacts>/monitoring/ground_truth/; a few seconds)
python scripts/check_processed.py
python scripts/build_ground_truth.py

# 9. Nothing to run: month-2026-09 above ran the pipeline. To run it by
#    hand (about 10 minutes; months by the rule, --test-month to choose):
#    python scripts/run_pipeline.py --wait

# 10. Review and approve the newest pending version (the human gate);
#     approval triggers deployment
python scripts/approve_model.py

# 11. Follow the deployment until the endpoint serves that version: about 4 min (measured: 3 min 32 s in run 2, from Creating to InService; see docs/results/2026-11-29-run2/deploy-watch.txt)
python scripts/watch_endpoint.py --version <N printed by approve_model.py>

# 12. Send September test rows and compare predictions with actual trips
python scripts/invoke_endpoint.py --rows 10
python scripts/invoke_endpoint.py --zone 161 --start "2026-09-15 07:00" --rows 6   # Midtown rush hour

# 13. Nothing to run: the drift baseline for the deployed version is built
#     automatically when the endpoint reaches InService (see Deployment).
#     Check it's there, then run the drift demo below:
aws s3 ls "s3://$(terraform -chdir=terraform/environments/dev output -raw artifacts_bucket_name)/monitoring/baseline/" --recursive
#     Manual fallback if it's missing (the baseline alarm emails you):
#     python scripts/setup_drift_baseline.py

# Before the session ends (optional; the sandbox is wiped anyway): delete the
# endpoint, its configs and models (Terraform doesn't own them)
python scripts/delete_endpoint.py
```

Rough durations per step, from the sandbox runs:

| Step | Takes |
|---|---|
| 2. Bootstrap the state bucket | under a minute |
| 3. `terraform apply` (includes the MLflow App) | about 5 min |
| 7. Ingest (download about 250 MB once, verify, upload) | a few minutes |
| 7. Continuous training after ingest (4 Glue runs, 2 pipeline runs, one at a time) | about 35 min; Glue 2–3 min of run time each (139 s measured), pipeline about 10 min (10 min 9 s and 10 min 21 s measured) |
| 11. First deployment to InService | about 4 min (measured: 3 min 32 s in run 2, from Creating to InService; see docs/results/2026-11-29-run2/deploy-watch.txt) |
| 13. Drift baseline (automatic, after InService) | under a minute |
| 8. Ground truth | under a minute |
| Drift demo (below) | about 25 min |
| Model-quality demo (below) | about 10 min, plus the drift demo's January traffic |

## Pipeline and MLflow

**What the pipeline does:** `scripts/run_pipeline.py`
1. uploads the step code;
2. creates or updates the SageMaker pipeline (`src/pipeline/pipeline.py`);
3. starts it with the current git commit as a parameter.

`--dry-run` prints the definition without calling AWS. `--param NAME=VALUE`
overrides any pipeline parameter for one execution (e.g. `--param MaxDepth=3`).

**The champion** is the latest (highest-numbered) Approved version in the
model package group, looked up by the Evaluate step itself at run time, so
it works however the execution was started. Approval is what deploys a
version, so normally it is the version the endpoint serves (or is rolling
out). It differs only if the endpoint was changed by hand, or a newer
version was approved but its deployment failed (the deploy alarm emails
you); the champion is the Registry's answer either way. With nothing
Approved, the champion gate is skipped and the record says
"no champion: baseline gate only".

**Champion gate rule:** `1 - challenger MAE / champion MAE >=
MinChampionImprovement` (default 0.0, so a win or a tie passes). A retrain on
the same data and code reproduces the champion exactly (seeded XGBoost; every
run so far gave MAE 4.6486), so it ties and is registered for a person to
decide. Rejecting ties would make every unchanged retrain fail, and would
block a model trained on fresher data that is merely as good on the test
month. Use `--param MinChampionImprovement=0.01` to demand 1% better.

**Champion-challenger demo** (champion: the latest Approved version; in a
fresh session approve one first). Expected values measured locally in the
same XGBoost image with v2 as champion (MAE 4.6486):

| Run | Command | Expected |
|---|---|---|
| Weak challenger | `python scripts/run_pipeline.py --wait --param MaxDepth=3` | MAE 4.7758: baseline gate passes (7.02% better), **fails at `ChampionGateFailed`**: "challenger MAE 4.7758 vs champion v2 MAE 4.6486: 2.74% worse ... short by 2.74%" |
| Weaker still | `python scripts/run_pipeline.py --wait --param MaxDepth=1` | MAE 4.9579: **fails at `BaselineGateFailed`**: "3.48% below the ... baseline MAE 5.1365; at least 5.00% required, short by 1.52%" |
| Normal retrain | `python scripts/run_pipeline.py --wait` | MAE 4.6486, a **tie** with v2: both gates pass, a new version is registered (PendingManualApproval) with `champion_gate=tie` in its metadata |

Each run takes about 10 minutes. `python scripts/approve_model.py` shows the
champion comparison of a pending version before you approve (answer N to
leave it pending).

**What the outcome means:**
- **Succeeded:** a new model version is waiting for approval.
- **Failed at `BaselineGateFailed`:** the model didn't beat the baseline by
  `MinImprovement` (default 5%); the message gives both MAEs and the shortfall.
- **Failed at `ChampionGateFailed`:** the model beat the baseline but is worse
  than the champion by more than `MinChampionImprovement` allows (default 0:
  no worse); the message gives both MAEs, the champion version and the
  shortfall.

Either way the run is recorded in MLflow.

```bash
# Registered versions
aws sagemaker list-model-packages \
  --model-package-group-name "$(terraform -chdir=terraform/environments/dev output -raw model_package_group_name)" \
  --query 'ModelPackageSummaryList[].{version:ModelPackageVersion,status:ModelApprovalStatus,created:CreationTime}' \
  --output table

# The MLflow App and its UI
aws sagemaker describe-mlflow-app \
  --arn "$(terraform -chdir=terraform/environments/dev output -raw mlflow_app_arn)" \
  --query '{name:Name,status:Status,mlflow:MlflowVersion}' --output table
aws sagemaker create-presigned-mlflow-app-url \
  --arn "$(terraform -chdir=terraform/environments/dev output -raw mlflow_app_arn)" \
  --query AuthorizedUrl --output text
```

**Only the project's MLflow App is used.**
- **Where it comes from:** `run_pipeline.py` reads it from
  `terraform output mlflow_app_arn`.
- **If it's missing or not ready:** the script stops before changing
  anything. It never picks another app, because a recycled sandbox can contain
  apps left by previous users.

```bash
terraform -chdir=terraform/environments/dev apply                         # create/fix it, then rerun
python scripts/run_pipeline.py --wait --no-mlflow                         # or run without tracking
terraform -chdir=terraform/environments/dev apply -var mlflow_fallback_app_arn=<ARN>
python scripts/run_pipeline.py --wait --mlflow-arn <ARN>                  # or an app you choose explicitly
```

## Deployment

- **Approval triggers deployment:** approving a version (`approve_model.py`)
  is what deploys it. EventBridge invokes the Lambda
  `<project>-dev-deploy-endpoint`, which:
  1. re-reads the version;
  2. creates the model and an endpoint config (ml.m5.large ×1, 100% data
     capture to `s3://<artifacts>/datacapture/`);
  3. creates or updates the endpoint `<project>-dev-zone-demand`.
- **Logs:** each decision is a JSON log line in
  `/aws/lambda/<project>-dev-deploy-endpoint`.
- **Repeats are safe:** a repeated event for the deployed version does nothing.
- **Failures alert:** a failed deployment is retried, and alarms by email via
  the `<project>-dev-alerts` topic.
- **Cleanup:** the endpoint, configs and models aren't Terraform's.
  `delete_endpoint.py` removes them, matching only this project's names.

**The drift baseline follows the deployed version.** When the endpoint
reaches InService (after a create, an update or a rollback), an EventBridge
rule invokes the Lambda `<project>-dev-drift-baseline`, which:
1. re-reads the endpoint, and stops if it isn't InService any more;
2. traces the served model to its package and pipeline run (model
   `<endpoint>-vN` must point to version N of our group, trained under
   `s3://<artifacts>/pipeline/`); any mismatch is an error, never a guess;
3. does nothing if `monitoring/baseline/vN/baseline.json` exists; otherwise
   builds it from that run's training + validation features.

- **Logs:** one JSON line per decision in
  `/aws/lambda/<project>-dev-drift-baseline`.
- **Failures alert:** a failed build is retried twice, and the alarm
  `<project>-dev-drift-baseline-errors` emails the alerts topic. Until a
  baseline exists, the hourly drift check skips with "no baseline for
  version N".
- **Manual fallback:** `python scripts/setup_drift_baseline.py` (same code;
  `--force` rebuilds an existing baseline).

```bash
# What the baseline Lambda decided
aws logs tail "/aws/lambda/$(terraform -chdir=terraform/environments/dev output -raw drift_baseline_function_name)" --since 1h --format short
```

## Continuous training

**The flow.** An upload to `s3://<data>/raw/yellow/` sends an Object Created
event to EventBridge; the rule invokes the router Lambda
`<project>-dev-ct-router`, which:
1. accepts only a month in `config/data-manifest.json`, at its pinned key and
   size (anything else is logged and ignored);
2. applies the month rule from `config/data.yaml` (`src/ct/months.py`, the
   same code `run_pipeline.py` uses): test on this month, train on the month
   before; drift months and months whose train month isn't listed, or isn't
   in `raw/` yet, are processed without a pipeline run;
3. starts the Step Functions flow `<project>-dev-ct-flow` with the execution
   name `month-YYYY-MM`. A month that already has a flow is a duplicate and
   starts nothing (StartExecution also refuses a second execution with the
   same name, so two events at once can't either).

The flow runs the Glue job for the month and its train month (queued if Glue
is busy), waits while any other execution of the pipeline runs, starts the
pipeline with `TrainMonth`/`TestMonth`, and polls it. It ends:
- **Succeeded, "candidate registered"**: both gates passed; the version is
  PendingManualApproval and waits for `approve_model.py`.
- **Succeeded, "not registered: a gate rejected the challenger"**: the output
  lists the failed gate and its message. A gate saying no is a normal outcome.
- **Failed** (Glue failed, the pipeline couldn't be started, or it failed
  outside the gates): the alarm `<project>-dev-ct-flow-failed` emails the
  alerts topic. A failing router alarms too.

It never approves or deploys anything. Every router decision is a JSON log
line in `/aws/lambda/<project>-dev-ct-router`.

**A new real month** (e.g. 2026-10, once TLC publishes it): add it to
`config/data.yaml`, pin it with `python scripts/ingest_data.py --write-manifest`,
merge that through a pull request and `terraform apply` (the router gets the
new list), then `python scripts/release_month.py 2026-10`.

**A month that must run again** (its execution name is taken):
`aws stepfunctions start-execution --state-machine-arn "$SFN" --name month-2026-09-rerun1 --input '<the original execution's input>'`.

### Continuous-training demo (from an empty sandbox)

What it proves: data arriving starts training by itself, with the default
gates, and nothing is approved or deployed without a person.
(Champion-challenger was proven separately with the `MaxDepth` runs; see
"Champion-challenger demo" above.)

2026-10 isn't published yet (TLC answered 403 on 2026-12-05), so 2026-09 is
held back at ingest and "released" afterwards. Expected values were measured
locally in the same XGBoost image, on Glue output reproduced locally
(identical to the AWS runs' features).

| Step | Command | Expect |
|---|---|---|
| 1. Start-up | steps 1–6 above | pipeline created, no versions |
| 2. Ingest everything except the month to release | `python scripts/ingest_data.py --hold-back 2026-09` | flows `month-2026-07` and `month-2026-01`: processed only. `month-2026-08` trains by itself (train 07, test 08) and ends "not registered": **BaselineGateFailed**, MAE 3.7732 vs baseline 3.7969, 0.63% better, 5% needed (measured live, see docs/results/2026-12-05-continuous-training/). Still no versions |
| 3. Release the new month | `python scripts/release_month.py 2026-09` | flow `month-2026-09`: Glue (08, 09), pipeline train 08 / test 09. MAE **4.6486**, 9.50% better than the baseline (5.1365); no Approved version, so `champion_gate` is "no champion: baseline gate only". The flow ends "candidate registered": **v1, PendingManualApproval** (about 15 min) |
| 4. Approve the first champion | `python scripts/approve_model.py` (y), then `python scripts/watch_endpoint.py --version 1` | the only step a person takes; v1 deploys and is the champion from now on |
| 5. The same month again | `python scripts/release_month.py 2026-09 --force` | router log: "ignored: this month already has a flow (duplicate event)"; no new execution, no second pipeline run |
| 6. Evidence | `aws stepfunctions list-executions --state-machine-arn "$SFN"`; the `month-2026-09` execution graph in the Step Functions console; `aws logs tail /aws/lambda/<project>-dev-ct-router --since 2h` | |

v1 is the same model every earlier run produced (train 2026-08, test 2026-09,
MAE 4.6486), so the drift and model-quality demos apply unchanged.

## Drift demo

Run this with the endpoint InService and its baseline built (automatic; step 13). It
takes about 25 minutes:

| Step | Command | Takes |
|---|---|---|
| 1. Normal traffic | `python scripts/send_traffic.py --month 2026-09 --rows 1000` | ~3.5 min at 5 req/s |
| 2. Drift check: expect no drift | the `run_drift_check.py --start … --end …` command step 1 prints, after ~3 min | seconds |
| 3. Drift traffic | `python scripts/send_traffic.py --month 2026-01 --rows 2000` | ~7 min |
| 4. Drift check: expect drift on `rolling_mean_7d` | the command step 3 prints, after ~3 min | seconds |
| 5. Alarm email | `<endpoint>-feature-drift` → alerts topic | within ~5–10 min of step 4 |

- **Why wait ~3 minutes:** capture files land a few minutes after the
  requests.
- **Hourly checks:** the scheduled check runs at 5 past each hour on the
  previous hour.
- **Earlier reports:** `python scripts/run_drift_check.py --list 5` shows the
  latest reports.

## Model-quality demo

Drift says the inputs changed; the quality check says whether the model is
actually worse, by joining each prediction with the actual trips for its
zone and hour (the inference ID, `"<zone>|<pickup hour>"`, that
`send_traffic.py` sends with every request). Needs the ground truth (step 8)
and at least 2,000 matched requests in the window.

| Step | Command | Expect |
|---|---|---|
| 1. September traffic | `python scripts/send_traffic.py --month 2026-09 --rows 2000` (~7 min) | |
| 2. Quality check | the `run_quality_check.py --start … --end …` command step 1 prints, after ~3 min | ok: MAE ≈ 4.53, WAPE ≈ 22.7%, **ratio ≈ 0.975** |
| 3. January traffic | the drift demo's step 3 (same command: 2,000 rows) | |
| 4. Quality check | the `run_quality_check.py` command step 3 printed | ok: MAE ≈ 4.61, WAPE ≈ 25.4%, **ratio ≈ 0.991** |

The expected values were measured locally on the same rows with the same
model (see [monitoring.md](monitoring.md#model-quality-is-the-model-actually-worse));
the endpoint's numbers should match to a few decimals.

- **What it shows:** January drifts (the drift alarm fires) but the model is
  not measurably worse on it, so the quality alarm (`<endpoint>-model-quality`,
  MAE more than 1.25× the evaluation MAE) stays quiet. That is the real
  data's answer; the alarm path itself is covered by the tests.
- **The 1,000-row drift traffic is too little:** fewer than 2,000 matched rows
  are skipped (the ratio's sampling noise is too large below that).
- **Hourly checks:** the scheduled check runs at 10 past each hour on the
  previous hour.
- **Earlier reports:** `python scripts/run_quality_check.py --list 5`.
- **Where the ID is stored:** in each capture record's `eventMetadata`. To
  see it: `python scripts/invoke_endpoint.py --rows 1`, wait ~3 minutes, then
  read the newest file under `s3://<artifacts>/datacapture/<endpoint>/AllTraffic/`.

## CI/CD setup

One time, in GitHub:

```bash
gh secret set ALERT_EMAIL                  # alert_email for plan/apply (sensitive, not in plan output)
./scripts/setup_github_environments.sh     # environments: main only; apply needs your approval
```

**Repo variables:** `AWS_ACCOUNT_ID`, `AWS_REGION` and `PROJECT_NAME`. Only
`AWS_ACCOUNT_ID` changes per sandbox.

**The first apply in each sandbox runs from the laptop,** because it creates
the OIDC provider and the CI roles.

**If a workflow fails at "Assume …":**
- **Usual cause:** `AWS_ACCOUNT_ID` is from an expired sandbox. The job
  summary says so and lists the fix.
- **If the sandbox is current:** the summary gives the CloudTrail command
  that shows the `sub` claim AWS received. Compare it with
  `terraform -chdir=terraform/environments/dev output github_oidc_subjects`.

## SageMaker Studio (viewing only)

**What it's for:** looking at what the project created. Studio is not part of
the project's workflow: nothing is built, trained, approved or deployed from
it. Everything it shows comes from Terraform and the scripts:
- pipelines and their executions;
- the model registry (`<project>-dev-zone-demand`);
- the MLflow App;
- the endpoint;
- the S3 buckets.

**Where it comes from:** the sandbox creates its own Studio domain at the
start of each session, and this project doesn't create one. Checked read-only
on 2026-11-29:
- **The domain:** `Test-SageMaker-Studio-Domain`, with IAM auth and one user
  profile, `CloudUser`. It's created by the sandbox's own CloudFormation (its
  execution role is named `cfst-…-SageMakerExecutionRole-…`).
- **Can't create our own:** `sagemaker:CreateDomain` is an explicit deny for
  the sandbox user (service control policy), so Terraform couldn't create one.
  The account also has no default VPC.

So Studio isn't in Terraform. Open the sandbox's domain as `CloudUser`.

### Open Studio

```bash
# The sandbox's domain (by its exact name)
DOMAIN_ID=$(aws sagemaker list-domains \
  --query "Domains[?DomainName=='Test-SageMaker-Studio-Domain' && Status=='InService'].DomainId | [0]" \
  --output text)
echo "${DOMAIN_ID}"   # d-xxxxxxxxxxxx; "None" means the sandbox didn't create it this time

# A one-time sign-in URL: open it within 5 minutes; the session lasts up to 12 hours
aws sagemaker create-presigned-domain-url \
  --domain-id "${DOMAIN_ID}" \
  --user-profile-name CloudUser \
  --expires-in-seconds 300 \
  --session-expiration-duration-in-seconds 43200 \
  --query AuthorizedUrl --output text
```

- **The URL is a credential:** paste it into a browser, don't share or commit
  it.
- **The console route:** SageMaker AI console > Domains >
  `Test-SageMaker-Studio-Domain` > User profiles > `CloudUser` > Launch >
  Studio.

**What to look at:**

| In Studio | What it shows |
|---|---|
| Pipelines > `<project>-dev-zone-demand` | executions, the step graph, each step's status and logs |
| Models > Registered models > `<project>-dev-zone-demand` | versions, approval status, the `evaluation.json` metrics, `git_sha` and `mlflow_run_id` metadata |
| Applications > MLflow > `<project>-dev-mlflow` | one run per pipeline execution (params, metrics, `evaluation.json`) |
| Deployments > Endpoints > `<project>-dev-zone-demand` | the endpoint, its config, data capture |

**Keep it to viewing:**
- **Studio's role isn't ours:** it runs with the sandbox's execution role,
  not one of this project's scoped roles, so it may be able to change things.
- **Make changes the normal way:** approve with `scripts/approve_model.py`
  (the human gate), and change infrastructure through Terraform and pull
  requests.
- **Don't start apps:** if you open a notebook or a JupyterLab or Code Editor
  space, that starts an app on an instance, which costs money until it's
  stopped. Stop it when you're done (Studio > Running instances).

### Deleting a domain (for reference)

The sandbox's domain is the sandbox's: don't delete it, it goes when the
sandbox is wiped. If you ever have to remove a domain elsewhere, SageMaker
refuses to delete a domain that still has things in it. The order is:

1. **Delete every app**, in every user profile and space, and wait until each
   is `Deleted`.
2. **Delete the spaces.**
3. **Delete the user profiles.**
4. **Delete the domain.** `RetentionPolicy` decides whether its home EFS
   volume is kept (`Retain`, the default) or deleted (`Delete`).

```bash
# 1. apps (repeat for each; list first)
aws sagemaker list-apps --domain-id-equals "${DOMAIN_ID}" \
  --query 'Apps[?Status!=`Deleted`].{type:AppType,name:AppName,user:UserProfileName,space:SpaceName,status:Status}' --output table
aws sagemaker delete-app --domain-id "${DOMAIN_ID}" --app-type <AppType> --app-name <AppName> \
  --space-name <SpaceName>            # or: --user-profile-name <UserProfileName>
# 2. spaces
aws sagemaker list-spaces --domain-id-equals "${DOMAIN_ID}" --query 'Spaces[].SpaceName' --output text
aws sagemaker delete-space --domain-id "${DOMAIN_ID}" --space-name <SpaceName>
# 3. user profiles
aws sagemaker delete-user-profile --domain-id "${DOMAIN_ID}" --user-profile-name <UserProfileName>
# 4. the domain
aws sagemaker delete-domain --domain-id "${DOMAIN_ID}" --retention-policy HomeEfsFileSystem=Delete
```

## Known issues

- Glue (EMRFS) writes a `processed_$folder$` marker object at the bucket root next to `processed/`; the Glue role allows Put/Delete on that exact key only.
- On Windows, Python can pick up a different `terraform.exe` from `C:\Windows\System32` than your shell does; the scripts use the one on PATH, or set `TERRAFORM_BIN=/path/to/terraform` (or pass `--bucket`).
- The pipeline's Register step always calls `CreateModelPackageGroup` (with tags) on the group Terraform already created; the SageMaker role allows Create/Describe/AddTags on that one group's ARN only.
- GitHub OIDC subjects for this repository include the owner and repo IDs (`repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:…`); trust policies with the name-only form never match.
- SageMaker Model Monitor is closed to new customers; drift monitoring is our own Lambda (see [monitoring.md](monitoring.md)).
- Studio in the sandbox runs as the sandbox's own role: it can list the project buckets and describe pipelines and model packages, but can't read objects in the buckets.
