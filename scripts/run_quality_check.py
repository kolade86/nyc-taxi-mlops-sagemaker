#!/usr/bin/env python3
"""Run the model-quality check now, or show recent quality reports, in plain language.

    python scripts/run_quality_check.py                   # the last hour, now
    python scripts/run_quality_check.py --start 2026-12-05T15:00Z --end 2026-12-05T15:30Z
    python scripts/run_quality_check.py --hours 2
    python scripts/run_quality_check.py --list 5          # latest reports, read-only

The check runs in the quality Lambda (the one EventBridge Scheduler invokes
every hour), so a manual run publishes metrics and a report like an hourly
one: a degraded result can trigger the alarm email. send_traffic.py prints
the exact --start/--end for the traffic it sent.

Exit code: 0 ok or skipped, 2 degraded, 1 the Lambda failed.
"""

from __future__ import annotations

import argparse
import json
import sys

import boto3

from endpoint_info import from_terraform, region

PREFIX = "monitoring/quality/"


def describe(report: dict) -> list[str]:
    """A report as lines a person can read."""
    window = report.get("window", {})
    lines = [f"Model-quality check on {report.get('endpoint')} (version {report.get('version')}), "
             f"window {window.get('start', '?')[:16]} .. {window.get('end', '?')[:16]} UTC"]
    counts = (f"  {report.get('requests', 0):,} requests, {report.get('matched_rows', 0):,} matched with actual trips")
    extras = [f"{report[k]:,} {label}" for k, label in (
        ("without_id", "without an inference ID"), ("unusable", "not one row/one prediction"),
        ("duplicates", "repeated IDs counted once"), ("bad_id", "unreadable IDs"),
        ("no_ground_truth", "without ground truth")) if report.get(k)]
    lines.append(counts + (f" ({'; '.join(extras)})" if extras else ""))
    if report.get("status") == "skipped":
        lines.append(f"  SKIPPED: {report.get('reason')}")
    else:
        wape = report.get("wape")
        lines.append(f"  MAE  {report['mae']:.3f} trips per zone-hour (at evaluation: {report['evaluation_mae']:.3f})")
        lines.append(f"  RMSE {report['rmse']:.2f}, WAPE " + (f"{wape:.1%}" if wape is not None else "n/a (no trips)"))
        ratio, threshold = report["mae_vs_evaluation"], report.get("threshold")
        change = f"{abs(ratio - 1):.1%} {'worse' if ratio > 1 else 'better'} than at evaluation"
        if report["status"] == "degraded":
            lines.append(f"  RESULT: DEGRADED, MAE {ratio:.3f}x evaluation ({change}), above {threshold}; "
                         "the alarm emails the alerts topic")
        else:
            lines.append(f"  RESULT: ok, MAE {ratio:.3f}x evaluation ({change}), threshold {threshold}")
    if report.get("report"):
        lines.append(f"  report: {report['report']}")
    return lines


def recent_reports(s3, bucket: str, count: int) -> list[dict]:
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PREFIX):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".json")]
    reports = []
    for key in sorted(keys)[-count:]:  # <YYYY/MM/DD>/<timestamp>-<status>.json sorts by time
        report = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        report["report"] = f"s3://{bucket}/{key}"
        reports.append(report)
    return reports


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, help="window length ending now (default 1)")
    parser.add_argument("--start", help="window start, ISO time, e.g. 2026-12-05T15:00Z")
    parser.add_argument("--end", help="window end, ISO time")
    parser.add_argument("--min-rows", type=int, help="override the minimum matched rows (default 2000)")
    parser.add_argument("--list", type=int, metavar="N", help="show the latest N reports instead of running a check")
    parser.add_argument("--function", help="default: terraform output quality_function_name")
    parser.add_argument("--artifacts-bucket", help="for --list; default: terraform output artifacts_bucket_name")
    parser.add_argument("--region")
    args = parser.parse_args(argv)
    session = boto3.Session(region_name=region(args.region))

    if args.list:
        bucket = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
        reports = recent_reports(session.client("s3"), bucket, args.list)
        if not reports:
            print("No model-quality reports yet.")
        for report in reports:
            print("\n".join(describe(report)) + "\n")
        return 0

    payload = {k: v for k, v in {"hours": args.hours, "start": args.start, "end": args.end,
                                 "min_rows": args.min_rows}.items() if v is not None}
    function = from_terraform(args.function, "quality_function_name")
    response = session.client("lambda").invoke(FunctionName=function, Payload=json.dumps(payload).encode())
    body = json.loads(response["Payload"].read())
    if response.get("FunctionError"):
        print(f"The quality Lambda failed: {body.get('errorMessage')}\nSee its logs: /aws/lambda/{function}")
        return 1
    print("\n".join(describe(body)))
    return 2 if body.get("status") == "degraded" else 0


if __name__ == "__main__":
    sys.exit(main())
