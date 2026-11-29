#!/usr/bin/env python3
"""Set up Model Monitor data-quality monitoring for the deployed endpoint.

    python scripts/setup_monitoring.py              # baseline + hourly schedule
    python scripts/setup_monitoring.py --run-now    # one monitoring run now, last hour of traffic
    python scripts/setup_monitoring.py --recreate   # rebuild baseline and schedule

Run after the endpoint is InService (scripts/watch_endpoint.py).

Why a script and not Terraform: the endpoint is created by the deployment
Lambda when a version is approved, not by Terraform, so Terraform can't
reference it, and a schedule must name an existing endpoint. The CloudWatch
alarm on the drift metrics is in Terraform (modules/monitoring) because it
only needs the endpoint and schedule *names*, which are fixed.

1. Baseline input: the training + validation features of the run that
   produced the deployed version (s3://<artifacts>/pipeline/<name>/<execution>/
   features/{train,validation}), label column removed, headerless: the same
   7 columns in the same order as the captured requests, so Model Monitor
   names both _c0.._c6 and compares like with like.
2. Baselining job (Model Monitor analyzer image) -> statistics.json and
   constraints.json in s3://<artifacts>/monitoring/baseline/. The drift
   check is pinned to the robust distance and a 0.1 threshold (the
   defaults; see docs/monitoring.md for why they fit January's drift).
3. Data-quality job definition + hourly schedule <endpoint>-data-quality,
   CloudWatch metrics on. Reports go to s3://<artifacts>/monitoring/reports/.
--run-now: a one-time schedule <endpoint>-data-quality-now with
   ScheduleExpression "NOW" over the last --window-hours of captured traffic
   (supported by CreateMonitoringSchedule: ScheduleConfig.ScheduleExpression
   = NOW with DataAnalysisStartTime/EndTime offsets).

AWS calls create a processing job, job definitions and schedules; run it
yourself with the sandbox credentials. Their jobs run as the SageMaker
execution role.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime, timezone

import boto3
import pandas as pd
from botocore.exceptions import ClientError

from endpoint_info import deployed, from_terraform, region

HOURLY = "cron(0 * ? * * *)"
PROC = "/opt/ml/processing"
DRIFT_THRESHOLD = 0.1


def names(endpoint: str) -> dict:
    return {
        "hourly_schedule": f"{endpoint}-data-quality",
        "hourly_job_definition": f"{endpoint}-dq",
        "now_schedule": f"{endpoint}-data-quality-now",
        "now_job_definition_prefix": f"{endpoint}-dq-now-",
    }


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def monitor_image(region_name: str) -> str:
    from sagemaker.core import image_uris

    return image_uris.retrieve(framework="model-monitor", region=region_name)


def s3_split(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key


# ---- 1. baseline input -------------------------------------------------------


def run_prefix_of_deployed_version(sm, endpoint: str) -> str:
    """s3://<artifacts>/pipeline/<name>/<execution> of the deployed version."""
    state = deployed(sm, endpoint)
    if not state or state["status"] != "InService":
        sys.exit(f"Endpoint {endpoint} is not InService ({state and state['status']}). Run scripts/watch_endpoint.py first.")
    model = sm.describe_model(ModelName=state["model"])
    container = model.get("PrimaryContainer") or model["Containers"][0]
    package = sm.describe_model_package(ModelPackageName=container["ModelPackageName"])
    model_data = package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    print(f"Deployed: version {state['version']} ({state['model']})")
    return model_data.split("/models/", 1)[0]


def baseline_input_csv(train_csv: bytes, validation_csv: bytes) -> str:
    """Training + validation rows without the label (first column), headerless."""
    parts = [pd.read_csv(io.BytesIO(raw), header=None) for raw in (train_csv, validation_csv)]
    features = pd.concat(parts, ignore_index=True).iloc[:, 1:]
    return features.to_csv(header=False, index=False, lineterminator="\n")


def upload_baseline_input(s3, run_prefix: str, artifacts: str) -> str:
    bucket, prefix = s3_split(run_prefix)
    raw = [s3.get_object(Bucket=bucket, Key=f"{prefix}/features/{c}/{c}.csv")["Body"].read() for c in ("train", "validation")]
    body = baseline_input_csv(*raw)
    key = "monitoring/baseline/input/training_features.csv"
    s3.put_object(Bucket=artifacts, Key=key, Body=body.encode())
    print(f"Baseline input: {body.count(chr(10)):,} rows -> s3://{artifacts}/{key}")
    return f"s3://{artifacts}/monitoring/baseline/input/"


# ---- 2. baselining job ----------------------------------------------------------


def run_baselining_job(sm, *, endpoint, image, role, input_uri, output_uri, instance_type) -> str:
    name = f"{endpoint}-baseline-{stamp()}"
    sm.create_processing_job(
        ProcessingJobName=name,
        RoleArn=role,
        AppSpecification={"ImageUri": image},
        ProcessingInputs=[{
            "InputName": "baseline_dataset_input",
            "S3Input": {"S3Uri": input_uri, "LocalPath": f"{PROC}/input/baseline_dataset_input",
                        "S3DataType": "S3Prefix", "S3InputMode": "File"},
        }],
        ProcessingOutputConfig={"Outputs": [{
            "OutputName": "monitoring_output",
            "S3Output": {"S3Uri": output_uri, "LocalPath": f"{PROC}/output", "S3UploadMode": "EndOfJob"},
        }]},
        ProcessingResources={"ClusterConfig": {"InstanceCount": 1, "InstanceType": instance_type, "VolumeSizeInGB": 20}},
        StoppingCondition={"MaxRuntimeInSeconds": 1800},
        # Same environment the SageMaker SDK's suggest_baseline() passes to the analyzer
        Environment={
            "dataset_format": json.dumps({"csv": {"header": False, "output_columns_position": "START"}}),
            "dataset_source": f"{PROC}/input/baseline_dataset_input",
            "output_path": f"{PROC}/output",
            "publish_cloudwatch_metrics": "Disabled",
        },
    )
    print(f"Baselining job {name} started (about 5-8 minutes)...")
    sm.get_waiter("processing_job_completed_or_stopped").wait(
        ProcessingJobName=name, WaiterConfig={"Delay": 30, "MaxAttempts": 60}
    )
    job = sm.describe_processing_job(ProcessingJobName=name)
    if job["ProcessingJobStatus"] != "Completed":
        sys.exit(f"Baselining job {job['ProcessingJobStatus']}: {job.get('FailureReason') or job.get('ExitMessage')}")
    print("  completed")
    return name


def pin_drift_check(constraints: dict, threshold: float = DRIFT_THRESHOLD) -> tuple[dict, list[str]]:
    """Make the drift settings explicit (robust distance, threshold, metrics on).

    These are the analyzer's defaults; writing them down means the behaviour
    doesn't depend on a default changing. Returns (constraints, changes).
    """
    config = constraints.setdefault("monitoring_config", {})
    dist = config.setdefault("distribution_constraints", {})
    wanted = {"perform_comparison": "Enabled", "comparison_threshold": threshold, "comparison_method": "Robust"}
    changes = [f"{k}: {dist.get(k)!r} -> {v!r}" for k, v in wanted.items() if dist.get(k) != v]
    dist.update(wanted)
    if config.get("emit_metrics") != "Enabled":
        changes.append(f"emit_metrics: {config.get('emit_metrics')!r} -> 'Enabled'")
        config["emit_metrics"] = "Enabled"
    return constraints, changes


def review_baseline(s3, output_uri: str, threshold: float) -> tuple[str, str]:
    bucket, prefix = s3_split(output_uri.rstrip("/"))
    stats = json.loads(s3.get_object(Bucket=bucket, Key=f"{prefix}/statistics.json")["Body"].read())
    constraints = json.loads(s3.get_object(Bucket=bucket, Key=f"{prefix}/constraints.json")["Body"].read())
    print(f"Baseline: {stats['dataset']['item_count']:,} rows")
    for f in stats["features"]:
        num = f.get("numerical_statistics", {})
        print(f"  {f['name']:<5} {f['inferred_type']:<10} mean {num.get('mean', float('nan')):9.3f}  max {num.get('max', float('nan')):9.1f}")
    constraints, changes = pin_drift_check(constraints, threshold)
    if changes:
        s3.put_object(Bucket=bucket, Key=f"{prefix}/constraints.json", Body=json.dumps(constraints, indent=2).encode())
        print("  constraints.json drift settings made explicit: " + "; ".join(changes))
    else:
        print(f"  drift check: robust distance, threshold {threshold} (as generated)")
    return f"{output_uri.rstrip('/')}/statistics.json", f"{output_uri.rstrip('/')}/constraints.json"


# ---- 3. job definitions and schedules ---------------------------------------------


def create_job_definition(sm, *, name, endpoint, image, role, statistics, constraints, reports_uri, instance_type):
    sm.create_data_quality_job_definition(
        JobDefinitionName=name,
        DataQualityBaselineConfig={
            "ConstraintsResource": {"S3Uri": constraints},
            "StatisticsResource": {"S3Uri": statistics},
        },
        DataQualityAppSpecification={"ImageUri": image, "Environment": {"publish_cloudwatch_metrics": "Enabled"}},
        DataQualityJobInput={"EndpointInput": {
            "EndpointName": endpoint, "LocalPath": f"{PROC}/input/endpoint",
            "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated",
        }},
        DataQualityJobOutputConfig={"MonitoringOutputs": [{"S3Output": {
            "S3Uri": reports_uri, "LocalPath": f"{PROC}/output", "S3UploadMode": "EndOfJob",
        }}]},
        JobResources={"ClusterConfig": {"InstanceCount": 1, "InstanceType": instance_type, "VolumeSizeInGB": 20}},
        RoleArn=role,
        StoppingCondition={"MaxRuntimeInSeconds": 1800},
    )


def schedule_status(sm, name: str) -> str | None:
    try:
        return sm.describe_monitoring_schedule(MonitoringScheduleName=name)["MonitoringScheduleStatus"]
    except ClientError as error:
        if error.response["Error"]["Code"] in ("ResourceNotFound", "ValidationException"):
            return None
        raise


def delete_schedule(sm, name: str) -> None:
    if schedule_status(sm, name) is None:
        return
    sm.delete_monitoring_schedule(MonitoringScheduleName=name)
    for _ in range(60):  # deletion is asynchronous
        if schedule_status(sm, name) is None:
            return
        time.sleep(5)
    sys.exit(f"Schedule {name} still exists after 5 minutes")


def delete_job_definition(sm, name: str) -> None:
    try:
        sm.delete_data_quality_job_definition(JobDefinitionName=name)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("ResourceNotFound", "ValidationException"):
            raise


def create_schedule(sm, *, name, job_definition, expression, window_hours=None):
    config = {"ScheduleExpression": expression}
    if window_hours:
        config.update({"DataAnalysisStartTime": f"-PT{window_hours}H", "DataAnalysisEndTime": "-PT0H"})
    try:
        sm.create_monitoring_schedule(
            MonitoringScheduleName=name,
            MonitoringScheduleConfig={
                "ScheduleConfig": config,
                "MonitoringJobDefinitionName": job_definition,
                "MonitoringType": "DataQuality",
            },
        )
    except ClientError as error:
        message = error.response["Error"].get("Message", "")
        sys.exit(
            f"CreateMonitoringSchedule failed: {error.response['Error']['Code']}: {message}\n"
            "If this says the endpoint already has a schedule, the account allows only one per\n"
            "endpoint: rely on the hourly run, or delete it with --replace-hourly-with-run-now."
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-now", action="store_true", help="start a one-time monitoring run over recent traffic")
    parser.add_argument("--window-hours", type=int, default=1, help="--run-now: hours of traffic to analyse (default 1)")
    parser.add_argument("--replace-hourly-with-run-now", action="store_true",
                        help="--run-now: delete the hourly schedule first (only if one schedule per endpoint is allowed)")
    parser.add_argument("--recreate", action="store_true", help="rebuild the baseline and the hourly schedule")
    parser.add_argument("--drift-threshold", type=float, default=DRIFT_THRESHOLD)
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--endpoint")
    parser.add_argument("--artifacts-bucket")
    parser.add_argument("--role-arn")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    artifacts = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
    role = from_terraform(args.role_arn, "sagemaker_execution_role_arn")
    region_name = region(args.region)
    session = boto3.Session(region_name=region_name)
    sm, s3 = session.client("sagemaker"), session.client("s3")
    n = names(endpoint)
    image = monitor_image(region_name)
    baseline_uri = f"s3://{artifacts}/monitoring/baseline/"
    reports_uri = f"s3://{artifacts}/monitoring/reports/"
    common = dict(endpoint=endpoint, image=image, role=role, reports_uri=reports_uri, instance_type=args.instance_type)

    if args.run_now:
        if args.replace_hourly_with_run_now:
            delete_schedule(sm, n["hourly_schedule"])
        job_def = sm.describe_data_quality_job_definition(JobDefinitionName=n["hourly_job_definition"])
        baseline = job_def["DataQualityBaselineConfig"]
        delete_schedule(sm, n["now_schedule"])  # the previous one-time run, if any
        for old in sm.list_data_quality_job_definitions(EndpointName=endpoint, NameContains=n["now_job_definition_prefix"])["JobDefinitionSummaries"]:
            delete_job_definition(sm, old["MonitoringJobDefinitionName"])
        now_def = f"{n['now_job_definition_prefix']}{stamp()}"
        create_job_definition(sm, name=now_def, statistics=baseline["StatisticsResource"]["S3Uri"],
                              constraints=baseline["ConstraintsResource"]["S3Uri"], **common)
        create_schedule(sm, name=n["now_schedule"], job_definition=now_def, expression="NOW", window_hours=args.window_hours)
        print(f"One-time run {n['now_schedule']} started over the last {args.window_hours} h of traffic "
              "(about 10-20 minutes). Follow it with: python scripts/monitoring_report.py")
        return 0

    status = schedule_status(sm, n["hourly_schedule"])
    if status and not args.recreate:
        print(f"Schedule {n['hourly_schedule']} already exists ({status}). Use --recreate to rebuild it.")
        return 0
    if args.recreate:
        delete_schedule(sm, n["hourly_schedule"])
        delete_job_definition(sm, n["hourly_job_definition"])

    run_prefix = run_prefix_of_deployed_version(sm, endpoint)
    input_uri = upload_baseline_input(s3, run_prefix, artifacts)
    run_baselining_job(sm, endpoint=endpoint, image=image, role=role, input_uri=input_uri,
                       output_uri=baseline_uri, instance_type=args.instance_type)
    statistics, constraints = review_baseline(s3, baseline_uri, args.drift_threshold)
    create_job_definition(sm, name=n["hourly_job_definition"], statistics=statistics, constraints=constraints, **common)
    create_schedule(sm, name=n["hourly_schedule"], job_definition=n["hourly_job_definition"], expression=HOURLY)
    print(f"Hourly schedule {n['hourly_schedule']} created; CloudWatch metrics on. The first run starts "
          "at the next full hour and analyses the previous hour's captured traffic.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
