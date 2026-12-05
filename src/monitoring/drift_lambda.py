"""Hourly drift check on the endpoint's captured requests (AWS Lambda).

Replaces SageMaker Model Monitor (closed to new customers). Triggered every
hour by EventBridge Scheduler, or on demand by scripts/run_drift_check.py:

    1. find the deployed version (endpoint -> config -> model <endpoint>-vN)
       and load its baseline: s3://<artifacts>/monitoring/baseline/v<N>/baseline.json
       (built automatically on InService by baseline_lambda.py)
    2. read the data capture records whose inference time falls in the window
       (default: the last hour) and parse each request's CSV rows
    3. per feature: drift distance against the baseline (src/monitoring/drift.py,
       the same code as scripts/drift_analysis.py)
    4. publish CloudWatch metrics (FeatureDrift per feature, MaxFeatureDrift,
       RowsAnalysed), write a JSON report to monitoring/reports/, log a summary

Too few rows in the window -> skipped (only RowsAnalysed is published), so
the alarm on MaxFeatureDrift never fires on noise.

Pure Python (standard library + boto3 from the Lambda runtime): no numpy
layer needed, see drift.py. baseline.py gives the baseline's key.

Event (all optional):
    {"start": "2026-11-29T17:00:00Z", "end": "2026-11-29T18:00:00Z"}   or
    {"hours": 2}                                                        (ending now)
    {"min_rows": 100}                                                   (override)
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

import baseline as B
import drift
# Capture reading is shared with the model-quality check (capture.py)
from capture import hour_prefixes, parse_time, records, request_rows, window  # noqa: F401

logger = logging.getLogger()
logger.setLevel(logging.INFO)

MODEL_VERSION = re.compile(r"-v(\d+)$")
_clients: dict = {}


def client(name: str):
    if name not in _clients:
        _clients[name] = boto3.client(name)
    return _clients[name]


def settings() -> dict:
    return {
        "endpoint": os.environ["ENDPOINT_NAME"],
        "bucket": os.environ["ARTIFACTS_BUCKET"],
        "capture_prefix": os.environ.get("CAPTURE_PREFIX", "datacapture/").rstrip("/") + "/",
        "baseline_prefix": os.environ.get("BASELINE_PREFIX", "monitoring/baseline/").rstrip("/") + "/",
        "reports_prefix": os.environ.get("REPORTS_PREFIX", "monitoring/reports/").rstrip("/") + "/",
        "namespace": os.environ["METRIC_NAMESPACE"],
        # 500: below ~325 rows the sampling allowance alone exceeds the 0.1
        # threshold, and at 500 January-level drift was flagged in 100% of
        # simulated runs while September never was (docs/monitoring.md).
        "min_rows": int(os.environ.get("MIN_ROWS", "500")),
        "threshold": float(os.environ.get("DRIFT_THRESHOLD", str(drift.THRESHOLD))),
    }


# ---- deployed version and baseline ----------------------------------------------


def deployed_version(sm, endpoint: str) -> int | None:
    ep = sm.describe_endpoint(EndpointName=endpoint)
    config = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
    match = MODEL_VERSION.search(config["ProductionVariants"][0]["ModelName"])
    return int(match.group(1)) if match else None


def load_baseline(s3, bucket: str, key: str) -> dict:
    data = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    data["cdfs"] = {f: drift.Cdf.from_json(data["features"][f]) for f in data["columns"]}
    return data


# ---- captured requests ---------------------------------------------------------------


def read_window(s3, bucket: str, prefixes: list[str], start: datetime, end: datetime,
                columns: int) -> tuple[list[list[float]], int, int]:
    """(rows, requests, malformed rows) for captures with inferenceTime in [start, end)."""
    rows, requests, malformed = [], 0, 0
    for record in records(s3, bucket, prefixes, start, end):
        requests += 1
        for csv_row in request_rows(record):
            try:
                values = [float(v) for v in csv_row.split(",")]
            except ValueError:
                malformed += 1
                continue
            if len(values) != columns:
                malformed += 1
                continue
            rows.append(values)
    return rows, requests, malformed


# ---- metrics ---------------------------------------------------------------------------


def metric_data(endpoint: str, results: list[dict] | None, rows: int, at: datetime) -> list[dict]:
    """CloudWatch datapoints: RowsAnalysed always; drift metrics only when checked."""
    dims = [{"Name": "EndpointName", "Value": endpoint}]
    data = [{"MetricName": "RowsAnalysed", "Dimensions": dims, "Timestamp": at, "Value": float(rows), "Unit": "Count"}]
    if results:
        for r in results:
            data.append({
                "MetricName": "FeatureDrift",
                "Dimensions": dims + [{"Name": "Feature", "Value": r["feature"]}],
                "Timestamp": at, "Value": r["robust"], "Unit": "None",
            })
        data.append({
            "MetricName": "MaxFeatureDrift", "Dimensions": dims, "Timestamp": at,
            "Value": max(r["robust"] for r in results), "Unit": "None",
        })
    return data


# ---- handler -----------------------------------------------------------------------------


def handler(event=None, context=None, s3=None, sm=None, cloudwatch=None, now=None) -> dict:
    event = event or {}
    cfg = settings()
    s3, sm, cloudwatch = s3 or client("s3"), sm or client("sagemaker"), cloudwatch or client("cloudwatch")
    now = now or datetime.now(timezone.utc)
    min_rows = int(event.get("min_rows", cfg["min_rows"]))
    start, end = window(event, now)

    report = {
        "endpoint": cfg["endpoint"], "version": None, "window": {"start": start.isoformat(), "end": end.isoformat()},
        "threshold": cfg["threshold"], "min_rows": min_rows, "checked_at": now.isoformat(),
    }
    try:
        version = deployed_version(sm, cfg["endpoint"])
    except ClientError as error:
        if "Could not find" not in error.response["Error"].get("Message", ""):
            raise
        report.update(status="skipped", reason=f"endpoint {cfg['endpoint']} does not exist")
        return finish(report, cfg, s3, cloudwatch, rows=0, results=None, end=end, now=now)
    baseline_key = B.baseline_key(version, cfg["baseline_prefix"])
    report.update(version=version, baseline=f"s3://{cfg['bucket']}/{baseline_key}")
    try:
        baseline = load_baseline(s3, cfg["bucket"], baseline_key)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("NoSuchKey", "404"):
            raise
        report.update(status="skipped", reason=(f"no baseline for version {version}: the baseline Lambda builds it when the endpoint "
                                                  "reaches InService (check its logs and alarm); fallback: scripts/setup_drift_baseline.py"))
        return finish(report, cfg, s3, cloudwatch, rows=0, results=None, end=end, now=now)

    capture_base = f"{cfg['capture_prefix']}{cfg['endpoint']}/AllTraffic/"
    rows, requests, malformed = read_window(
        s3, cfg["bucket"], hour_prefixes(capture_base, start, end), start, end, len(baseline["columns"]))
    report.update(requests=requests, rows=len(rows), malformed_rows=malformed, baseline_rows=baseline["rows"])

    if len(rows) < min_rows:
        report.update(status="skipped", reason=f"{len(rows)} rows in the window, fewer than {min_rows}")
        return finish(report, cfg, s3, cloudwatch, rows=len(rows), results=None, end=end, now=now)

    current = {f: [row[i] for row in rows] for i, f in enumerate(baseline["columns"])}
    results = drift.compare(baseline["cdfs"], current, baseline["columns"], cfg["threshold"])
    violations = [r for r in results if r["violation"]]
    report.update(
        status="drift" if violations else "ok",
        features=results,
        violations=[r["feature"] for r in violations],
        max_feature_drift=max(r["robust"] for r in results),
    )
    return finish(report, cfg, s3, cloudwatch, rows=len(rows), results=results, end=end, now=now)


def finish(report: dict, cfg: dict, s3, cloudwatch, rows: int, results, end: datetime, now: datetime) -> dict:
    # Metrics carry the time of the check (not the window end), so the alarm
    # evaluates them straight away, also for a manual check of an older window
    cloudwatch.put_metric_data(Namespace=cfg["namespace"], MetricData=metric_data(cfg["endpoint"], results, rows, now))
    key = f"{cfg['reports_prefix']}{end:%Y/%m/%d}/{end:%Y%m%dT%H%M%SZ}-{report['status']}.json"
    s3.put_object(Bucket=cfg["bucket"], Key=key, Body=json.dumps(report, indent=2, default=str).encode(),
                  ContentType="application/json")
    report["report"] = f"s3://{cfg['bucket']}/{key}"
    log_summary(report)
    return report


def log_summary(report: dict) -> None:
    head = (f"drift check {report['status'].upper()}: {report['endpoint']} v{report['version']}, "
            f"{report.get('rows', 0)} rows from {report.get('requests', 0)} requests, "
            f"{report['window']['start']} .. {report['window']['end']}")
    logger.info(head)
    if report.get("reason"):
        logger.info("  reason: %s", report["reason"])
    for r in report.get("features", []):
        logger.info("  %-16s distance %.4f (raw %.4f)%s", r["feature"], r["robust"], r["linf"],
                    "  >= threshold: DRIFT" if r["violation"] else "")
    logger.info("  report: %s", report["report"])
