"""Hourly model-quality check: predictions vs actual trips (AWS Lambda).

Drift (drift_lambda.py) says the inputs changed; this says whether the model
is actually worse. Triggered every hour by EventBridge Scheduler, or on
demand by scripts/run_quality_check.py:

    1. the deployed version, traced endpoint -> model -> model package
       (baseline.resolve_source), and its evaluation MAE from the package's
       evaluation.json (ModelMetrics.ModelQuality)
    2. captured requests in the window (capture.py) with their inferenceId
       and prediction
    3. join on inferenceId with the ground truth (ground_truth.py) and score
       with the pipeline's metric functions (quality.py -> evaluate.py)
    4. CloudWatch metrics ModelMAE, ModelWAPE, MatchedRows, MAEvsEvaluation,
       each with EndpointName + ModelVersion, and with EndpointName alone
       (what the alarm watches, so it survives new versions); JSON report
       under monitoring/quality/

Fewer matched rows than MIN_MATCHED_ROWS -> skipped (only MatchedRows is
published), so the alarm never fires on noise.

Ground truth comes after the fact. GROUND_TRUTH_DELAY_HOURS shifts the
scheduled window back by that much, so it checks requests old enough for
their actuals to exist; requests whose month has no ground truth yet are
counted (no_ground_truth, missing_months), not treated as errors. The demo
months are historical, so the delay is 0 here; in production it would be
the time until actuals land (TLC trip data: weeks).

Event (all optional):
    {"start": "2026-12-05T15:00:00Z", "end": "2026-12-05T16:00:00Z"}   or
    {"hours": 2}                                                        (ending now - delay)
    {"min_rows": 500}                                                   (override)
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone

import boto3
from botocore.exceptions import ClientError

import baseline as B
import capture
import ground_truth as G
import quality as Q

logger = logging.getLogger()
logger.setLevel(logging.INFO)

_clients: dict = {}


class QualityError(RuntimeError):
    """The check can't run for the deployed version. Raised, so the
    invocation fails and the checker's error alarm emails the alerts topic."""


def client(name: str):
    if name not in _clients:
        _clients[name] = boto3.client(name)
    return _clients[name]


def settings() -> dict:
    def prefix(name, default):
        return os.environ.get(name, default).rstrip("/") + "/"

    return {
        "endpoint": os.environ["ENDPOINT_NAME"],
        "group": os.environ["MODEL_PACKAGE_GROUP"],
        "bucket": os.environ["ARTIFACTS_BUCKET"],
        "capture_prefix": prefix("CAPTURE_PREFIX", "datacapture/"),
        "ground_truth_prefix": prefix("GROUND_TRUTH_PREFIX", G.DEFAULT_PREFIX),
        "reports_prefix": prefix("REPORTS_PREFIX", "monitoring/quality/"),
        "namespace": os.environ["METRIC_NAMESPACE"],
        "min_rows": int(os.environ.get("MIN_MATCHED_ROWS", str(Q.MIN_MATCHED_ROWS))),
        "threshold": float(os.environ.get("MAE_RATIO_THRESHOLD", str(Q.MAE_RATIO_THRESHOLD))),
        "delay_hours": float(os.environ.get("GROUND_TRUTH_DELAY_HOURS", "0")),
    }


# ---- inputs ----------------------------------------------------------------------------


def evaluation_mae(sm, s3, package_arn: str, bucket: str) -> tuple[float, str]:
    """(MAE, evaluation.json URI) recorded for the version at registration."""
    package = sm.describe_model_package(ModelPackageName=package_arn)
    uri = (package.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri") or "")
    if not uri.startswith(f"s3://{bucket}/pipeline/"):
        raise QualityError(f"{package_arn} has no evaluation.json under s3://{bucket}/pipeline/ (ModelQuality: {uri or 'none'})")
    obj_bucket, _, obj_key = uri[len("s3://"):].partition("/")
    report = json.loads(s3.get_object(Bucket=obj_bucket, Key=obj_key)["Body"].read())
    try:
        return float(report["regression_metrics"]["mae"]["value"]), uri
    except (KeyError, TypeError, ValueError):
        raise QualityError(f"{uri} has no regression_metrics.mae.value") from None


def ground_truth_loader(s3, bucket: str, prefix: str):
    def load(month: str) -> G.GroundTruth | None:
        try:
            body = s3.get_object(Bucket=bucket, Key=G.key(month, prefix))["Body"].read()
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise
        return G.GroundTruth(json.loads(body))
    return load


# ---- metrics ---------------------------------------------------------------------------


def metric_data(endpoint: str, version: int | None, scores: dict | None, matched: int, at: datetime) -> list[dict]:
    """Each value twice: per version, and per endpoint (the alarm's series)."""
    values = [("MatchedRows", float(matched), "Count")]
    if scores:
        values += [("ModelMAE", scores["mae"], "None"), ("MAEvsEvaluation", scores["mae_vs_evaluation"], "None")]
        if scores["wape"] is not None:
            values.append(("ModelWAPE", scores["wape"], "None"))
    endpoint_dim = [{"Name": "EndpointName", "Value": endpoint}]
    dim_sets = [endpoint_dim] + ([endpoint_dim + [{"Name": "ModelVersion", "Value": str(version)}]] if version else [])
    return [{"MetricName": name, "Dimensions": dims, "Timestamp": at, "Value": value, "Unit": unit}
            for name, value, unit in values for dims in dim_sets]


# ---- handler ---------------------------------------------------------------------------


def handler(event=None, context=None, s3=None, sm=None, cloudwatch=None, now=None) -> dict:
    event = event or {}
    cfg = settings()
    s3, sm, cloudwatch = s3 or client("s3"), sm or client("sagemaker"), cloudwatch or client("cloudwatch")
    now = now or datetime.now(timezone.utc)
    min_rows = int(event.get("min_rows", cfg["min_rows"]))
    start, end = capture.window(event, now - timedelta(hours=cfg["delay_hours"]))
    report = {
        "endpoint": cfg["endpoint"], "version": None,
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "threshold": cfg["threshold"], "min_rows": min_rows, "delay_hours": cfg["delay_hours"],
        "checked_at": now.isoformat(),
    }

    try:
        source = B.resolve_source(sm, cfg["endpoint"], cfg["group"], cfg["bucket"])
    except ClientError as error:
        if "Could not find" not in error.response["Error"].get("Message", ""):
            raise
        report.update(status="skipped", reason=f"endpoint {cfg['endpoint']} does not exist")
        return finish(report, cfg, s3, cloudwatch, None, 0, end, now)
    except B.BaselineError as error:
        raise QualityError(f"can't tell which version is deployed: {error}") from None
    eval_mae, eval_uri = evaluation_mae(sm, s3, source["package_arn"], cfg["bucket"])
    report.update(version=source["version"], evaluation=eval_uri, evaluation_mae=eval_mae)

    capture_base = f"{cfg['capture_prefix']}{cfg['endpoint']}/AllTraffic/"
    preds, read_counts = Q.predictions(
        capture.records(s3, cfg["bucket"], capture.hour_prefixes(capture_base, start, end), start, end))
    matched, join_counts = Q.join(preds, ground_truth_loader(s3, cfg["bucket"], cfg["ground_truth_prefix"]))
    report.update(**read_counts, **join_counts, matched_rows=len(matched))

    if len(matched) < min_rows:
        reason = f"{len(matched)} matched rows in the window, fewer than {min_rows}"
        if join_counts["missing_months"]:
            reason += f"; no ground truth for {', '.join(join_counts['missing_months'])} (python scripts/build_ground_truth.py)"
        if read_counts["without_id"]:
            reason += f"; {read_counts['without_id']} requests without an inference ID"
        report.update(status="skipped", reason=reason)
        return finish(report, cfg, s3, cloudwatch, None, len(matched), end, now)

    scores = Q.score(matched, eval_mae)
    report.update(scores, status="degraded" if Q.degraded(scores["mae_vs_evaluation"], cfg["threshold"]) else "ok")
    return finish(report, cfg, s3, cloudwatch, scores, len(matched), end, now)


def finish(report: dict, cfg: dict, s3, cloudwatch, scores, matched: int, end: datetime, now: datetime) -> dict:
    # Stamped with the check time (not the window), so the alarm evaluates
    # it straight away, also for an on-demand check of an older window
    cloudwatch.put_metric_data(Namespace=cfg["namespace"],
                               MetricData=metric_data(cfg["endpoint"], report["version"], scores, matched, now))
    key = f"{cfg['reports_prefix']}{end:%Y/%m/%d}/{end:%Y%m%dT%H%M%SZ}-{report['status']}.json"
    s3.put_object(Bucket=cfg["bucket"], Key=key, Body=json.dumps(report, indent=2, default=str).encode(),
                  ContentType="application/json")
    report["report"] = f"s3://{cfg['bucket']}/{key}"
    log_summary(report)
    return report


def log_summary(report: dict) -> None:
    logger.info("quality check %s: %s v%s, %s matched rows from %s requests, %s .. %s",
                report["status"].upper(), report["endpoint"], report["version"], report.get("matched_rows", 0),
                report.get("requests", 0), report["window"]["start"], report["window"]["end"])
    if report.get("reason"):
        logger.info("  reason: %s", report["reason"])
    if "mae" in report:
        logger.info("  MAE %.3f (evaluation %.3f, ratio %.3f, threshold %.2f), RMSE %.2f, WAPE %s",
                    report["mae"], report["evaluation_mae"], report["mae_vs_evaluation"], report["threshold"],
                    report["rmse"], f"{report['wape']:.3f}" if report["wape"] is not None else "n/a")
    for name in ("without_id", "unusable", "duplicates", "bad_id", "no_ground_truth"):
        if report.get(name):
            logger.info("  %s: %s", name, report[name])
    logger.info("  report: %s", report["report"])
