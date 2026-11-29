#!/usr/bin/env python3
"""Upsert the SageMaker pipeline and start an execution.

    python scripts/run_pipeline.py                # upload code, upsert, start
    python scripts/run_pipeline.py --wait         # ...and follow step status
    python scripts/run_pipeline.py --no-start     # upload code and upsert only
    python scripts/run_pipeline.py --dry-run      # print the definition, no AWS

Names, buckets and the role come from terraform output (see tf_output.py for
how the terraform binary is chosen; TERRAFORM_BIN overrides it), or from the
flags. Train and test months default to the months marked train and test in
config/data.yaml. The current git commit is recorded on the registered model.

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

TERMINAL = {"Succeeded", "Failed", "Stopped"}


def months_from_config() -> tuple[str | None, str | None]:
    """The months marked train and test in config/data.yaml."""
    import yaml

    config = yaml.safe_load((REPO_ROOT / "config" / "data.yaml").read_text(encoding="utf-8"))
    by_role = {m["role"]: f"{int(m['year']):04d}-{int(m['month']):02d}" for m in config["months"]}
    return by_role.get("train"), by_role.get("test")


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

    cfg_train, cfg_test = months_from_config()
    args.train_month = args.train_month or cfg_train
    args.test_month = args.test_month or cfg_test
    if not (args.train_month and args.test_month):
        sys.exit("No train/test month: mark them in config/data.yaml or pass --train-month/--test-month")
    args.git_sha = args.git_sha or git_sha()
    args.region = args.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    # The SDK's step validation builds a LocalSession that only reads the
    # region from the environment / AWS config, not from our boto session.
    os.environ.setdefault("AWS_DEFAULT_REGION", args.region)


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
        session=session,
    )


def upload_code(s3, bucket: str) -> None:
    prefix = f"pipeline/code/{code_hash()}"
    for name in CODE_FILES:
        key = f"{prefix}/{name}"
        s3.upload_file(str(PIPELINE_SRC / name), bucket, key)
        print(f"  uploaded s3://{bucket}/{key}")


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-bucket")
    parser.add_argument("--artifacts-bucket")
    parser.add_argument("--role-arn", help="SageMaker execution role (runs the pipeline and its jobs)")
    parser.add_argument("--model-package-group")
    parser.add_argument("--pipeline-name")
    parser.add_argument("--region", help="default: AWS_REGION or us-east-1")
    parser.add_argument("--train-month", help="YYYY-MM (default: role train in config/data.yaml)")
    parser.add_argument("--test-month", help="YYYY-MM (default: role test in config/data.yaml)")
    parser.add_argument("--git-sha", help="default: git rev-parse HEAD (+ -dirty)")
    parser.add_argument("--min-improvement", type=float, help="override MinImprovement (default 0.05)")
    parser.add_argument("--wait", action="store_true", help="follow the execution until it finishes")
    parser.add_argument("--no-start", action="store_true", help="upsert only")
    parser.add_argument("--dry-run", action="store_true", help="print the definition JSON; no AWS calls")
    args = parser.parse_args(argv)
    resolve(args)

    if args.dry_run:
        import boto3
        from sagemaker.core.workflow.pipeline_context import PipelineSession

        session = PipelineSession(
            boto_session=boto3.Session(region_name=args.region), default_bucket=args.artifacts_bucket
        )
        print(json.dumps(json.loads(build(args, session).definition()), indent=2))
        return 0

    import boto3
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    boto_session = boto3.Session(region_name=args.region)
    session = PipelineSession(boto_session=boto_session, default_bucket=args.artifacts_bucket)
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
    }
    if args.min_improvement is not None:
        parameters["MinImprovement"] = args.min_improvement

    sm = boto_session.client("sagemaker")
    started = sm.start_pipeline_execution(
        PipelineName=args.pipeline_name,
        PipelineParameters=[{"Name": k, "Value": str(v)} for k, v in parameters.items()],
        PipelineExecutionDisplayName=f"git-{args.git_sha[:12]}",
    )
    arn = started["PipelineExecutionArn"]
    print(f"Started {arn}")
    if not args.wait:
        print("Follow it in SageMaker Studio > Pipelines, or rerun with --wait.")
        return 0

    status = follow(sm, arn)
    print(f"Execution {status}")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
