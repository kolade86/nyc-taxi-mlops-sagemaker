#!/usr/bin/env python3
"""Build the drift baseline for the deployed model version (manual fallback).

    python scripts/setup_drift_baseline.py           # deployed version, skip if it exists
    python scripts/setup_drift_baseline.py --force   # rebuild

Normally not needed: the baseline Lambda (<project>-dev-drift-baseline)
builds it when the endpoint reaches InService. Use this if that failed (its
error alarm emails the alerts topic), or to rebuild with --force.

Same code as the Lambda (src/monitoring/baseline.py): the deployed version
is traced endpoint -> config -> model -> package -> pipeline run, and the
baseline is built from that run's training + validation features into
s3://<artifacts>/monitoring/baseline/v<N>/baseline.json. Replaces the Model
Monitor baselining job (closed to new customers; see docs/monitoring.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "monitoring"))

import baseline as B  # noqa: E402
import drift  # noqa: E402
from endpoint_info import from_terraform, region  # noqa: E402


def say(decision: str, **details) -> None:
    extra = ", ".join(f"{k}={v}" for k, v in details.items() if k not in ("features",))
    print(f"{decision}" + (f" ({extra})" if extra else ""))
    for uri in details.get("features", []):
        print(f"  reading {uri}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even if the baseline exists")
    parser.add_argument("--endpoint")
    parser.add_argument("--model-package-group")
    parser.add_argument("--artifacts-bucket")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    group = from_terraform(args.model_package_group, "model_package_group_name")
    artifacts = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
    session = boto3.Session(region_name=region(args.region))
    sm, s3 = session.client("sagemaker"), session.client("s3")

    try:
        source = B.resolve_source(sm, endpoint, group, artifacts)
    except B.BaselineError as error:
        sys.exit(f"Can't build the baseline: {error}")
    if source["status"] != "InService":
        sys.exit(f"Endpoint {endpoint} is {source['status']}. Run scripts/watch_endpoint.py first.")
    print(f"Deployed: version {source['version']} ({source['model']}); run {source['run_prefix']}")

    try:
        result = B.ensure_baseline(s3, source, artifacts, force=args.force, log=say)
    except B.BaselineError as error:
        sys.exit(f"Can't build the baseline: {error}")
    if result["action"] == "exists":
        print("Use --force to rebuild.")
        return 0

    baseline = result["baseline"]
    print(f"Baseline: {baseline['rows']:,} rows, {result['bytes'] / 1e6:.2f} MB -> {result['uri']}")
    for f in B.FEATURES:
        cdf = drift.Cdf.from_json(baseline["features"][f])
        print(f"  {f:<16} {len(cdf.values):6,} distinct values, mean {cdf.mean():8.3f}")
    print("The hourly drift check now uses it. Run one now: python scripts/run_drift_check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
