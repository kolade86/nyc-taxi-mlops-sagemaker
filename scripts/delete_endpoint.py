#!/usr/bin/env python3
"""Delete the endpoint, its monitoring, and the configs and models the Lambda created.

    python scripts/delete_endpoint.py           # list, ask, delete
    python scripts/delete_endpoint.py --dry-run # list only
    python scripts/delete_endpoint.py --yes     # no question

Terraform doesn't own these (each approval creates new ones), so this is the
cleanup. Only this project's resources are touched, in this order:
    monitoring schedules       <endpoint>-data-quality*  (on this endpoint)
    data-quality job defs      <endpoint>-dq*            (for this endpoint)
    endpoint          <endpoint>                       (exact name)
    endpoint configs  <endpoint>-v<n>-<timestamp>
    models            <endpoint>-v<n>
Schedules go first: SageMaker won't delete an endpoint that is still being
monitored. Model packages in the Registry, captured data and monitoring
reports in S3 are kept.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import boto3
from botocore.exceptions import ClientError

from endpoint_info import deployed, from_terraform, region


def ours(endpoint: str):
    configs = re.compile(rf"^{re.escape(endpoint)}-v\d+-\d{{8}}-\d{{6}}$")
    models = re.compile(rf"^{re.escape(endpoint)}-v\d+$")
    return configs, models


def monitoring_names(endpoint: str):
    """Schedule and job definition names setup_monitoring.py creates."""
    schedules = re.compile(rf"^{re.escape(endpoint)}-data-quality(-now)?$")
    job_definitions = re.compile(rf"^{re.escape(endpoint)}-dq(-now-\d{{8}}-\d{{6}})?$")
    return schedules, job_definitions


def list_monitoring(sm, endpoint: str) -> tuple[list[str], list[str]]:
    schedule_re, job_def_re = monitoring_names(endpoint)
    schedules = [s["MonitoringScheduleName"] for s in
                 sm.list_monitoring_schedules(EndpointName=endpoint)["MonitoringScheduleSummaries"]
                 if schedule_re.match(s["MonitoringScheduleName"])]
    job_defs = [j["MonitoringJobDefinitionName"] for j in
                sm.list_data_quality_job_definitions(EndpointName=endpoint)["JobDefinitionSummaries"]
                if job_def_re.match(j["MonitoringJobDefinitionName"])]
    return sorted(schedules), sorted(job_defs)


def wait_schedule_deleted(sm, name: str) -> None:
    for _ in range(60):
        try:
            sm.describe_monitoring_schedule(MonitoringScheduleName=name)
        except ClientError:
            return
        time.sleep(5)


def list_names(sm, endpoint: str) -> tuple[list[str], list[str]]:
    config_re, model_re = ours(endpoint)
    configs, models = [], []
    for page in sm.get_paginator("list_endpoint_configs").paginate(NameContains=endpoint):
        configs += [c["EndpointConfigName"] for c in page["EndpointConfigs"] if config_re.match(c["EndpointConfigName"])]
    for page in sm.get_paginator("list_models").paginate(NameContains=endpoint):
        models += [m["ModelName"] for m in page["Models"] if model_re.match(m["ModelName"])]
    return sorted(configs), sorted(models)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", help="default: terraform output endpoint_name")
    parser.add_argument("--dry-run", action="store_true", help="list what would be deleted")
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    sm = boto3.client("sagemaker", region_name=region(args.region))
    state = deployed(sm, endpoint)
    configs, models = list_names(sm, endpoint)
    schedules, job_defs = list_monitoring(sm, endpoint)

    print(f"Monitoring:       {schedules or '(none)'}")
    print(f"Job definitions:  {job_defs or '(none)'}")
    print(f"Endpoint:         {endpoint if state else '(none)'}" + (f"  [{state['status']}, version {state['version']}]" if state else ""))
    print(f"Endpoint configs: {configs or '(none)'}")
    print(f"Models:           {models or '(none)'}")
    if not (state or configs or models or schedules or job_defs):
        print("Nothing to delete.")
        return 0
    if args.dry_run:
        return 0
    if not args.yes and input("Delete all of the above? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing deleted.")
        return 1

    for name in schedules:
        sm.delete_monitoring_schedule(MonitoringScheduleName=name)
        wait_schedule_deleted(sm, name)
        print(f"  deleted monitoring schedule {name}")
    for name in job_defs:
        sm.delete_data_quality_job_definition(JobDefinitionName=name)
        print(f"  deleted job definition {name}")
    if state:
        sm.delete_endpoint(EndpointName=endpoint)
        print(f"Deleting endpoint {endpoint} (waiting, a few minutes)...")
        sm.get_waiter("endpoint_deleted").wait(EndpointName=endpoint, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
        print("  deleted")
    for name in configs:
        sm.delete_endpoint_config(EndpointConfigName=name)
        print(f"  deleted endpoint config {name}")
    for name in models:
        sm.delete_model(ModelName=name)
        print(f"  deleted model {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
