#!/usr/bin/env python3
"""Approve a model version in the Model Registry (the human gate).

    python scripts/approve_model.py                    # latest PendingManualApproval
    python scripts/approve_model.py --version 3
    python scripts/approve_model.py --description "MAE 9.5% under baseline; checked MLflow run"

Shows the version's evidence (gate metrics, git SHA, MLflow run ID) and asks
for confirmation, then sets ModelApprovalStatus = Approved. That status
change is what triggers deployment: EventBridge -> the deployment Lambda ->
endpoint. Follow it with scripts/watch_endpoint.py.
"""

from __future__ import annotations

import argparse
import json
import sys

import boto3

from endpoint_info import from_terraform, region


def list_versions(sm, group: str) -> list[dict]:
    versions = []
    for page in sm.get_paginator("list_model_packages").paginate(
        ModelPackageGroupName=group, SortBy="CreationTime", SortOrder="Descending"
    ):
        versions += page["ModelPackageSummaryList"]
    return versions


def pick(versions: list[dict], version: int | None) -> dict:
    if version is not None:
        for v in versions:
            if v.get("ModelPackageVersion") == version:
                return v
        sys.exit(f"Version {version} not found in the group.")
    pending = [v for v in versions if v["ModelApprovalStatus"] == "PendingManualApproval"]
    if not pending:
        sys.exit("No version is PendingManualApproval. Pass --version to choose one.")
    return pending[0]  # newest first


def evidence(sm, s3, arn: str) -> dict:
    """What a reviewer should look at: metadata and the evaluation metrics."""
    package = sm.describe_model_package(ModelPackageName=arn)
    meta = package.get("CustomerMetadataProperties", {})
    info = {"git_sha": meta.get("git_sha"), "mlflow_run_id": meta.get("mlflow_run_id")}
    uri = (
        package.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    )
    if uri:
        try:
            bucket, key = uri[len("s3://"):].split("/", 1)
            report = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
            info["model_mae"] = round(report["regression_metrics"]["mae"]["value"], 4)
            info["baseline_mae"] = round(report["baseline_metrics"]["mae"]["value"], 4)
            info["improvement_mae"] = f"{report['improvement']['mae_vs_baseline']:.1%}"
            if "champion_gate" in report:  # champion-challenger evaluations
                info["vs_champion"] = report["champion_gate"]["message"]
            info["evaluation"] = uri
        except Exception as exc:  # evidence is helpful, not required
            info["evaluation"] = f"{uri} (could not read: {exc})"
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", type=int, help="version to approve (default: latest pending)")
    parser.add_argument("--description", help="approval note stored on the version")
    parser.add_argument("--group", help="model package group (default: terraform output)")
    parser.add_argument("--region")
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    args = parser.parse_args(argv)

    group = from_terraform(args.group, "model_package_group_name")
    session = boto3.Session(region_name=region(args.region))
    sm, s3 = session.client("sagemaker"), session.client("s3")

    chosen = pick(list_versions(sm, group), args.version)
    arn, status = chosen["ModelPackageArn"], chosen["ModelApprovalStatus"]
    print(f"Version {chosen.get('ModelPackageVersion')} of {group}: {status}")
    print(f"  ARN: {arn}")
    for key, value in evidence(sm, s3, arn).items():
        print(f"  {key}: {value}")

    if status == "Approved":
        print("Already Approved; nothing to do. (Re-approving would not trigger a new deployment.)")
        return 0
    if not args.yes and input("Approve and deploy this version? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Not approved.")
        return 1

    caller = session.client("sts").get_caller_identity()["Arn"].rsplit("/", 1)[-1]
    description = args.description or f"Approved with scripts/approve_model.py by {caller}"
    sm.update_model_package(
        ModelPackageArn=arn, ModelApprovalStatus="Approved", ApprovalDescription=description
    )
    print(f"Approved: {arn}")
    print("Deployment starts automatically. Follow it with: python scripts/watch_endpoint.py "
          f"--version {chosen.get('ModelPackageVersion')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
