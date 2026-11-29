#!/usr/bin/env python3
"""Run the drift check now, or show recent drift reports, in plain language.

    python scripts/run_drift_check.py                     # check the last hour now
    python scripts/run_drift_check.py --hours 2
    python scripts/run_drift_check.py --start 2026-11-29T17:00Z --end 2026-11-29T18:00Z
    python scripts/run_drift_check.py --list 5            # latest reports (hourly + manual), read-only

The check runs in the drift Lambda (the same one EventBridge Scheduler
invokes every hour), so a manual run publishes metrics and a report just
like an hourly one: drift found here can trigger the alarm email.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import boto3

from endpoint_info import from_terraform, region


def describe(report: dict) -> list[str]:
    """A report as lines a person can read."""
    window = report.get("window", {})
    lines = [f"Drift check on {report.get('endpoint')} (version {report.get('version')}), "
             f"window {window.get('start', '?')[:16]} .. {window.get('end', '?')[:16]} UTC"]
    status = report.get("status")
    if status == "skipped":
        lines.append(f"  SKIPPED: {report.get('reason')}")
        return lines
    lines.append(f"  {report.get('rows', 0):,} rows from {report.get('requests', 0):,} requests"
                 + (f" ({report['malformed_rows']} malformed rows ignored)" if report.get("malformed_rows") else "")
                 + f", compared with {report.get('baseline_rows', 0):,} training rows")
    threshold = report.get("threshold", 0.1)
    for f in report.get("features", []):
        verdict = "DRIFT" if f["violation"] else "ok"
        mean = ""
        if not (math.isnan(f.get("mean_current", math.nan)) or math.isnan(f.get("mean_baseline", math.nan))):
            mean = f"   mean {f['mean_current']:.2f} now vs {f['mean_baseline']:.2f} in training"
        lines.append(f"  {f['feature']:<16} distance {f['robust']:.3f}  {verdict:<5}{mean}")
    if status == "drift":
        lines.append(f"  RESULT: drift on {', '.join(report.get('violations', []))} "
                     f"(distance >= {threshold}); the alarm emails the alerts topic")
    else:
        lines.append(f"  RESULT: no feature reaches {threshold}; requests look like the training data")
    if report.get("report"):
        lines.append(f"  report: {report['report']}")
    return lines


def recent_reports(s3, bucket: str, count: int) -> list[dict]:
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="monitoring/reports/"):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".json")]
    reports = []
    for key in sorted(keys)[-count:]:  # keys sort by time: <YYYY/MM/DD>/<timestamp>-<status>.json
        report = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        report["report"] = f"s3://{bucket}/{key}"
        reports.append(report)
    return reports


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, help="window length ending now (default 1)")
    parser.add_argument("--start", help="window start, ISO time, e.g. 2026-11-29T17:00Z")
    parser.add_argument("--end", help="window end, ISO time")
    parser.add_argument("--min-rows", type=int, help="override the minimum rows (default 500)")
    parser.add_argument("--list", type=int, metavar="N", help="show the latest N reports instead of running a check")
    parser.add_argument("--function", help="default: terraform output drift_function_name")
    parser.add_argument("--artifacts-bucket", help="for --list; default: terraform output artifacts_bucket_name")
    parser.add_argument("--region")
    args = parser.parse_args(argv)
    session = boto3.Session(region_name=region(args.region))

    if args.list:
        bucket = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
        reports = recent_reports(session.client("s3"), bucket, args.list)
        if not reports:
            print("No drift reports yet.")
        for report in reports:
            print("\n".join(describe(report)) + "\n")
        return 0

    payload = {k: v for k, v in {"hours": args.hours, "start": args.start, "end": args.end,
                                 "min_rows": args.min_rows}.items() if v is not None}
    function = from_terraform(args.function, "drift_function_name")
    response = session.client("lambda").invoke(FunctionName=function, Payload=json.dumps(payload).encode())
    body = json.loads(response["Payload"].read())
    if response.get("FunctionError"):
        print(f"The drift Lambda failed: {body.get('errorMessage')}\nSee its logs: /aws/lambda/{function}")
        return 1
    print("\n".join(describe(body)))
    return 2 if body.get("status") == "drift" else 0


if __name__ == "__main__":
    sys.exit(main())
