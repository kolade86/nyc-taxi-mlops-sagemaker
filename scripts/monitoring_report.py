#!/usr/bin/env python3
"""List Model Monitor runs for the endpoint and explain their violations.

    python scripts/monitoring_report.py              # latest runs of every schedule
    python scripts/monitoring_report.py --last 10
    python scripts/monitoring_report.py --metrics    # also the CloudWatch drift metrics

For each run: when, which schedule, status, and every violation in plain
language: the feature (real name, not _c6), the check, and what was
observed compared with the baseline. Read-only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone

import boto3
from botocore.exceptions import ClientError

from endpoint_info import from_terraform, region
from month_features import F

# Captured requests and the baseline have no header, so Model Monitor names
# the columns _c0.._c6, in the training feature order (src/pipeline/features.py).
FEATURES = F.FEATURES

CHECKS = {
    "baseline_drift_check": "distribution drifted from the training data",
    "data_type_check": "values of an unexpected type",
    "completeness_check": "too many missing values",
    "missing_column_check": "column missing from the requests",
    "extra_column_check": "unexpected extra column in the requests",
    "categorical_values_check": "unexpected category values",
}

STATUS = {
    "Completed": "no violations",
    "CompletedWithViolations": "VIOLATIONS found",
    "Failed": "failed",
    "Pending": "waiting to start",
    "InProgress": "running",
    "Stopped": "stopped",
    "Stopping": "stopping",
}

METRIC_NAMESPACES = ("/aws/sagemaker/Endpoints/data-metric", "aws/sagemaker/Endpoints/data-metrics")


def feature_name(column: str) -> str:
    match = re.fullmatch(r"_c(\d+)", column or "")
    if match and int(match.group(1)) < len(FEATURES):
        return f"{FEATURES[int(match.group(1))]} ({column})"
    return column


def numbers(description: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", description or "")]


def means(statistics: dict | None) -> dict:
    """{column: mean} from a Model Monitor statistics.json."""
    out = {}
    for f in (statistics or {}).get("features", []):
        mean = f.get("numerical_statistics", {}).get("mean")
        if mean is not None:
            out[f["name"]] = mean
    return out


def explain(violation: dict, current_stats: dict | None = None, baseline_stats: dict | None = None) -> str:
    """One violation as a sentence a person can read."""
    column = violation.get("feature_name", "?")
    check = violation.get("constraint_check_type", "?")
    text = f"{feature_name(column)}: {CHECKS.get(check, check)}"
    if check == "baseline_drift_check":
        values = numbers(violation.get("description", ""))
        if len(values) >= 2:
            text += f" (distance {values[0]:.3f}, threshold {values[1]:g})"
    current, baseline = means(current_stats).get(column), means(baseline_stats).get(column)
    if current is not None and baseline is not None:
        text += f"; mean {current:.2f} now vs {baseline:.2f} in training"
    if check != "baseline_drift_check" and violation.get("description"):
        text += f". {violation['description']}"
    return text


def explain_all(violations_file: dict, current_stats=None, baseline_stats=None) -> list[str]:
    return [explain(v, current_stats, baseline_stats) for v in violations_file.get("violations", [])]


# ---- AWS (read-only) --------------------------------------------------------------


def read_json(s3, uri: str) -> dict | None:
    bucket, _, key = uri[len("s3://"):].partition("/")
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except ClientError:
        return None


def report_uri(sm, processing_job_arn: str) -> str | None:
    job = sm.describe_processing_job(ProcessingJobName=processing_job_arn.rsplit("/", 1)[-1])
    outputs = job.get("ProcessingOutputConfig", {}).get("Outputs", [])
    return outputs[0]["S3Output"]["S3Uri"].rstrip("/") if outputs else None


def baseline_statistics(sm, s3, job_definition: str, cache: dict) -> dict | None:
    if job_definition not in cache:
        try:
            config = sm.describe_data_quality_job_definition(JobDefinitionName=job_definition)
            cache[job_definition] = read_json(s3, config["DataQualityBaselineConfig"]["StatisticsResource"]["S3Uri"])
        except ClientError:
            cache[job_definition] = None
    return cache[job_definition]


def print_metrics(cw, endpoint: str) -> None:
    """Which drift metrics exist for the endpoint, and their latest values."""
    print("\nCloudWatch drift metrics (feature_baseline_drift_*):")
    found = False
    for namespace in METRIC_NAMESPACES:
        metrics = cw.list_metrics(Namespace=namespace, Dimensions=[{"Name": "EndpointName", "Value": endpoint}])["Metrics"]
        for m in sorted((m for m in metrics if m["MetricName"].startswith("feature_baseline_drift")), key=lambda m: m["MetricName"]):
            found = True
            dims = {d["Name"]: d["Value"] for d in m["Dimensions"]}
            stats = cw.get_metric_statistics(
                Namespace=namespace, MetricName=m["MetricName"], Dimensions=m["Dimensions"],
                StartTime=datetime.now(timezone.utc) - timedelta(days=1), EndTime=datetime.now(timezone.utc),
                Period=3600, Statistics=["Maximum"],
            )["Datapoints"]
            latest = max(stats, key=lambda d: d["Timestamp"])["Maximum"] if stats else None
            column = m["MetricName"].removeprefix("feature_baseline_drift_")
            print(f"  {namespace}  {dims.get('ScheduleName')}  {feature_name(column):<26} latest {latest}")
    if not found:
        print("  none yet (published after the first run of a schedule)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", help="default: terraform output endpoint_name")
    parser.add_argument("--last", type=int, default=5, help="runs per schedule (default 5)")
    parser.add_argument("--metrics", action="store_true", help="also list the CloudWatch drift metrics")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    session = boto3.Session(region_name=region(args.region))
    sm, s3 = session.client("sagemaker"), session.client("s3")

    schedules = sm.list_monitoring_schedules(EndpointName=endpoint)["MonitoringScheduleSummaries"]
    if not schedules:
        print(f"No monitoring schedules on {endpoint}. Run scripts/setup_monitoring.py first.")
        return 0
    cache: dict = {}
    for schedule in schedules:
        name = schedule["MonitoringScheduleName"]
        print(f"\nSchedule {name} ({schedule['MonitoringScheduleStatus']})")
        runs = sm.list_monitoring_executions(
            MonitoringScheduleName=name, SortBy="ScheduledTime", SortOrder="Descending", MaxResults=args.last
        )["MonitoringExecutionSummaries"]
        if not runs:
            print("  no runs yet")
        for run in runs:
            status = run["MonitoringExecutionStatus"]
            print(f"  {run['ScheduledTime']:%Y-%m-%d %H:%M} UTC  {STATUS.get(status, status)}")
            if run.get("FailureReason"):
                print(f"    reason: {run['FailureReason']}")
            if status in ("Completed", "CompletedWithViolations") and run.get("ProcessingJobArn"):
                uri = report_uri(sm, run["ProcessingJobArn"])
                if not uri:
                    continue
                violations = read_json(s3, f"{uri}/constraint_violations.json") or {}
                current = read_json(s3, f"{uri}/statistics.json")
                baseline = baseline_statistics(sm, s3, run.get("MonitoringJobDefinitionName", ""), cache)
                if current:
                    print(f"    {current.get('dataset', {}).get('item_count', '?')} captured requests analysed")
                for line in explain_all(violations, current, baseline):
                    print(f"    - {line}")
                print(f"    report: {uri}/")
    if args.metrics:
        print_metrics(session.client("cloudwatch"), endpoint)
    return 0


if __name__ == "__main__":
    sys.exit(main())
