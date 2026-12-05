#!/usr/bin/env python3
"""Upsert the SageMaker pipeline and start an execution.

    python scripts/run_pipeline.py                # upload code, upsert, start
    python scripts/run_pipeline.py --wait         # ...and follow step status
    python scripts/run_pipeline.py --no-start     # upload code and upsert only
    python scripts/run_pipeline.py --dry-run      # print the definition, no AWS

Names, buckets and the role come from terraform output (see tf_output.py for
how the terraform binary is chosen; TERRAFORM_BIN overrides it), or from the
flags. Months follow the rule in config/data.yaml (src/ct/months.py): the
test month is --test-month or the newest "data" month, and the train months
are the ones right before it; the continuous-training flow uses the same
rule. The current git commit is recorded on the registered model, and is
the pipeline's default GitSha, so executions started by continuous training
record the code they run.

MLflow App (tracking URI):
  default                the project's app (terraform output mlflow_app_arn).
                         If it is missing or not ready, the script stops and
                         says why; nothing is upserted or started.
  --no-mlflow            run with tracking disabled
  --mlflow-arn ARN       log to another app, only when you choose it. The
                         pipeline role must be allowed to log to it:
                         terraform apply -var mlflow_fallback_app_arn=ARN
The script never picks another app on its own: a recycled sandbox account
can contain apps left by previous users, and the pipeline must not write to
apps we didn't create.

What it does in AWS (run it yourself, with the sandbox credentials):
  1. uploads src/pipeline/features.py and evaluate.py to
     s3://<artifacts>/pipeline/code/<content hash>/
  2. creates or updates the pipeline, run as the SageMaker execution role
  3. starts an execution (unless --no-start)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_SRC = REPO_ROOT / "src" / "pipeline"
CODE_FILES = ("features.py", "evaluate.py")
sys.path.insert(0, str(PIPELINE_SRC))
sys.path.insert(0, str(REPO_ROOT / "src" / "ct"))

import months  # noqa: E402  (src/ct/months.py: the month rule)

TERMINAL = {"Succeeded", "Failed", "Stopped"}
MLFLOW_READY = {"Created", "Updated"}
NO_MLFLOW = "none"
TF_DEV = "terraform -chdir=terraform/environments/dev"


def month_rule() -> dict:
    """The month rule configuration from config/data.yaml (src/ct/months.py)."""
    import yaml

    config = yaml.safe_load((REPO_ROOT / "config" / "data.yaml").read_text(encoding="utf-8"))
    return months.from_yaml(config)


def months_for(test_month: str | None, cfg: dict) -> tuple[str, str]:
    """(train months as "YYYY-MM[,YYYY-MM...]", test month) by the rule; exits if not plannable."""
    test_month = test_month or months.default_test_month(cfg)
    planned = months.plan(test_month, cfg)
    if planned["action"] != "pipeline":
        sys.exit(f"Can't train for test month {test_month}: {planned['reason']}")
    return ",".join(planned["train_months"]), test_month


def git_sha() -> str:
    """HEAD commit, with -dirty if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_hash() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((PIPELINE_SRC / name).read_bytes())
    return digest.hexdigest()[:12]


def resolve(args) -> None:
    """Fill unset flags from terraform output and config/data.yaml."""
    needed = {
        "data_bucket": "data_bucket_name",
        "artifacts_bucket": "artifacts_bucket_name",
        "role_arn": "sagemaker_execution_role_arn",
        "model_package_group": "model_package_group_name",
        "pipeline_name": "pipeline_name",
    }
    missing = {attr: out for attr, out in needed.items() if not getattr(args, attr)}
    if missing and args.dry_run:
        for attr in missing:  # placeholders: a dry run never calls terraform or AWS
            setattr(args, attr, f"<{attr}>")
        if args.role_arn == "<role_arn>":
            args.role_arn = "arn:aws:iam::000000000000:role/placeholder"
    elif missing:
        from tf_output import terraform_output

        for attr, out in missing.items():
            setattr(args, attr, terraform_output(out))

    args.train_month, args.test_month = months_for(args.test_month, month_rule())
    args.git_sha = args.git_sha or git_sha()
    args.region = args.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    # The SDK's step validation builds a LocalSession that only reads the
    # region from the environment / AWS config, not from our boto session.
    os.environ.setdefault("AWS_DEFAULT_REGION", args.region)


def mlflow_app_from_terraform() -> str:
    """terraform output mlflow_app_arn, or "" if unset or unreadable."""
    from tf_output import terraform_output

    try:
        return terraform_output("mlflow_app_arn")
    except SystemExit as exc:  # terraform_output exits with a message on failure
        print(f"WARNING: could not read mlflow_app_arn from terraform output: {exc}")
        return ""


def app_status(sm, arn: str) -> str | None:
    try:
        return sm.describe_mlflow_app(Arn=arn)["Status"]
    except Exception as exc:  # missing app, no permission, bad ARN
        print(f"WARNING: cannot describe MLflow App {arn}: {exc}")
        return None


class MlflowAppUnavailable(SystemExit):
    """The project's MLflow App can't be used; stop before touching the pipeline."""


def resolve_mlflow(args, sm) -> str:
    """The MLflow App ARN to pass to the pipeline, or "none".

    Only the project's app (from Terraform) is used by default. Any other app
    only when given explicitly with --mlflow-arn. Read-only calls.
    """
    if args.no_mlflow:
        print("MLflow tracking disabled for this execution (--no-mlflow).")
        return NO_MLFLOW
    if args.mlflow_arn:
        print(
            f"MLflow App (explicit --mlflow-arn): {args.mlflow_arn}\n"
            "  If this is not the project's app, the pipeline role must be allowed to log to it:\n"
            f"    {TF_DEV} apply -var mlflow_fallback_app_arn={args.mlflow_arn}\n"
            "  Otherwise the Evaluate step warns and carries on without MLflow."
        )
        return args.mlflow_arn

    arn = mlflow_app_from_terraform()
    if not arn:
        problem = "No project MLflow App in terraform output (create_mlflow_app = false, or apply did not create it)."
    else:
        status = app_status(sm, arn)
        if status in MLFLOW_READY:
            print(f"MLflow App: {arn} ({status})")
            return arn
        problem = f"Project MLflow App {arn} is not ready (status: {status})."
    raise MlflowAppUnavailable(
        f"ERROR: {problem}\n"
        "Nothing was upserted or started. Options:\n"
        f"  - create or fix it:          {TF_DEV} apply   (then rerun)\n"
        "  - run without tracking:      python scripts/run_pipeline.py --no-mlflow\n"
        "  - use an app you choose:     python scripts/run_pipeline.py --mlflow-arn ARN\n"
        f"                               after {TF_DEV} apply -var mlflow_fallback_app_arn=ARN"
    )


def build(args, session=None):
    from pipeline import build_pipeline

    return build_pipeline(
        name=args.pipeline_name,
        role_arn=args.role_arn,
        region=args.region,
        artifacts_bucket=args.artifacts_bucket,
        code_prefix=f"s3://{args.artifacts_bucket}/pipeline/code/{code_hash()}",
        model_package_group=args.model_package_group,
        data_bucket_default=args.data_bucket,
        train_month_default=args.train_month,
        test_month_default=args.test_month,
        mlflow_tracking_arn_default=getattr(args, "mlflow_tracking_arn", NO_MLFLOW),
        git_sha_default=args.git_sha,
        session=session,
    )


def upload_code(s3, bucket: str) -> None:
    prefix = f"pipeline/code/{code_hash()}"
    for name in CODE_FILES:
        key = f"{prefix}/{name}"
        s3.upload_file(str(PIPELINE_SRC / name), bucket, key)
        print(f"  uploaded s3://{bucket}/{key}")


def running_executions(sm, pipeline_name: str) -> list[dict]:
    """Executions of this pipeline still running (newest first).

    The GitHub concurrency group only serialises the workflow jobs, and each
    job just starts the pipeline and returns, so two dispatches a minute
    apart used to start two executions. This check is what stops that, for
    runs from GitHub and from the laptop alike.
    """
    page = sm.list_pipeline_executions(PipelineName=pipeline_name, SortBy="CreationTime",
                                       SortOrder="Descending", MaxResults=20)
    return [e for e in page.get("PipelineExecutionSummaries", []) if e.get("PipelineExecutionStatus") == "Executing"]


def follow(sm, execution_arn: str, poll_seconds: int = 30) -> str:
    """Print each step's status as it changes; return the final status."""
    seen: dict[str, str] = {}
    while True:
        steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
        for step in steps["PipelineExecutionSteps"]:
            name, status = step["StepName"], step["StepStatus"]
            if seen.get(name) != status:
                seen[name] = status
                reason = f"  ({step['FailureReason']})" if step.get("FailureReason") else ""
                print(f"  {time.strftime('%H:%M:%S')}  {name:<20} {status}{reason}")
        execution = sm.describe_pipeline_execution(PipelineExecutionArn=execution_arn)
        status = execution["PipelineExecutionStatus"]
        if status in TERMINAL:
            if execution.get("FailureReason"):
                print(f"  Execution failure reason: {execution['FailureReason']}")
            return status
        time.sleep(poll_seconds)


def parse_params(items: list[str], known: set[str]) -> dict:
    """["MaxDepth=3", ...] -> {"MaxDepth": "3"}; unknown names stop the run."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            sys.exit(f"--param {item!r}: expected NAME=VALUE")
        if name not in known:
            sys.exit(f"--param {name}: not a pipeline parameter (known: {', '.join(sorted(known))})")
        out[name] = value
    return out


def github_summary(arn: str, args) -> str:
    """Markdown for the GitHub Actions job summary (run-pipeline.yml)."""
    execution_id = arn.rsplit("/", 1)[-1]
    console = f"https://{args.region}.console.aws.amazon.com/sagemaker/home?region={args.region}#/pipelines"
    return "\n".join([
        f"## Pipeline execution started: `{execution_id}`",
        "",
        f"- Pipeline: `{args.pipeline_name}`",
        f"- Commit: `{args.git_sha}`",
        f"- Months: train `{args.train_month}`, test `{args.test_month}`",
        f"- MLflow: `{args.mlflow_tracking_arn}`" if args.mlflow_tracking_arn != NO_MLFLOW else "- MLflow: off",
        f"- Execution ARN: `{arn}`",
        f"- Console: [SageMaker pipelines]({console}) (or SageMaker Studio > Pipelines > {args.pipeline_name})",
        "",
        "Not waited for (about 15-20 minutes). Follow it with:",
        "",
        "```bash",
        f"aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn {arn} \\",
        "  --query 'PipelineExecutionSteps[].{step:StepName,status:StepStatus}' --output table",
        "```",
        "",
        "If both gates pass (baseline, then champion), a new version waits for approval: "
        "`python scripts/approve_model.py`.",
        "",
    ])


def write_github_summary(arn: str, args) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(github_summary(arn, args))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-bucket")
    parser.add_argument("--artifacts-bucket")
    parser.add_argument("--role-arn", help="SageMaker execution role (runs the pipeline and its jobs)")
    parser.add_argument("--model-package-group")
    parser.add_argument("--pipeline-name")
    parser.add_argument("--region", help="default: AWS_REGION or us-east-1")
    parser.add_argument("--test-month", help="YYYY-MM (default: the newest data month in config/data.yaml); "
                                             "the train months follow from the rule there")
    parser.add_argument("--git-sha", help="default: git rev-parse HEAD (+ -dirty)")
    parser.add_argument("--min-improvement", type=float, help="override MinImprovement (default 0.05)")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="override any pipeline parameter for this execution, e.g. --param MaxDepth=3 "
                             "or --param MinChampionImprovement=0.01 (repeatable)")
    parser.add_argument("--mlflow-arn", help="log to this MLflow App instead of the project's (explicit choice only)")
    parser.add_argument("--no-mlflow", action="store_true", help="run with MLflow tracking disabled")
    parser.add_argument("--wait", action="store_true", help="follow the execution until it finishes")
    parser.add_argument("--allow-concurrent", action="store_true",
                        help="start even if an execution of this pipeline is still running")
    parser.add_argument("--no-start", action="store_true", help="upsert only")
    parser.add_argument("--dry-run", action="store_true", help="print the definition JSON; no AWS calls")
    args = parser.parse_args(argv)
    resolve(args)

    # Telemetry is turned off in the session's SDK config (pipeline.SDK_CONFIG)
    from pipeline import make_session

    session = make_session(args.region, args.artifacts_bucket)

    if args.dry_run:
        args.mlflow_tracking_arn = NO_MLFLOW if args.no_mlflow else (args.mlflow_arn or "<mlflow_app_arn>")
        print(json.dumps(json.loads(build(args, session).definition()), indent=2))
        return 0

    boto_session = session.boto_session
    sm = boto_session.client("sagemaker")
    args.mlflow_tracking_arn = resolve_mlflow(args, sm)
    print(f"Pipeline {args.pipeline_name}: train {args.train_month}, test {args.test_month}, git {args.git_sha}")

    print("Upload step code:")
    upload_code(boto_session.client("s3"), args.artifacts_bucket)

    pipeline = build(args, session)
    pipeline.upsert(role_arn=args.role_arn, description="Zone-hour taxi demand: features, train, evaluate, gate, register")
    print(f"Upserted pipeline {args.pipeline_name}")
    if args.no_start:
        return 0

    parameters = {
        "DataBucket": args.data_bucket,
        "TrainMonth": args.train_month,
        "TestMonth": args.test_month,
        "GitSha": args.git_sha,
        "MlflowTrackingArn": args.mlflow_tracking_arn,
    }
    if args.min_improvement is not None:
        parameters["MinImprovement"] = args.min_improvement
    parameters.update(parse_params(args.param, {p.name for p in pipeline.parameters}))
    for name, value in parameters.items():
        if name not in ("DataBucket", "MlflowTrackingArn"):
            print(f"  {name} = {value}")

    running = running_executions(sm, args.pipeline_name)
    if running and not args.allow_concurrent:
        for e in running:
            print(f"Still running: {e['PipelineExecutionArn']} ({e.get('PipelineExecutionDisplayName', '')}, "
                  f"started {e.get('StartTime')})")
        print("Not starting another execution (the pipeline definition was upserted). Wait for it to finish, "
              "or pass --allow-concurrent.")
        return 1
    started = sm.start_pipeline_execution(
        PipelineName=args.pipeline_name,
        PipelineParameters=[{"Name": k, "Value": str(v)} for k, v in parameters.items()],
        PipelineExecutionDisplayName=f"git-{args.git_sha[:12]}",
    )
    arn = started["PipelineExecutionArn"]
    print(f"Started {arn}")
    write_github_summary(arn, args)
    if not args.wait:
        print("Follow it in SageMaker Studio > Pipelines, or rerun with --wait.")
        return 0

    status = follow(sm, arn)
    print(f"Execution {status}")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
