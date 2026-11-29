#!/usr/bin/env python3
"""Delete the endpoint and the configs and models the deployment Lambda created.

    python scripts/delete_endpoint.py           # list, ask, delete
    python scripts/delete_endpoint.py --dry-run # list only
    python scripts/delete_endpoint.py --yes     # no question

Terraform doesn't own these (each approval creates new ones), so this is the
cleanup. Only this project's resources are touched:
    endpoint          <endpoint>                       (exact name)
    endpoint configs  <endpoint>-v<n>-<timestamp>
    models            <endpoint>-v<n>
Model packages in the Registry, captured data and drift baselines/reports in S3
are kept. The drift monitor (Lambda, schedule, alarm) is Terraform's.
"""

from __future__ import annotations

import argparse
import re
import sys

import boto3

from endpoint_info import deployed, from_terraform, region


def ours(endpoint: str):
    configs = re.compile(rf"^{re.escape(endpoint)}-v\d+-\d{{8}}-\d{{6}}$")
    models = re.compile(rf"^{re.escape(endpoint)}-v\d+$")
    return configs, models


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

    print(f"Endpoint:         {endpoint if state else '(none)'}" + (f"  [{state['status']}, version {state['version']}]" if state else ""))
    print(f"Endpoint configs: {configs or '(none)'}")
    print(f"Models:           {models or '(none)'}")
    if not (state or configs or models):
        print("Nothing to delete.")
        return 0
    if args.dry_run:
        return 0
    if not args.yes and input("Delete all of the above? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing deleted.")
        return 1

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
