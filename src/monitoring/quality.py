"""Model-quality check logic: captured predictions joined with ground truth,
scored with the pipeline's own metric functions.

    captured request/response (+ inferenceId)  --join on inferenceId-->  actual trips
    -> MAE, RMSE, WAPE (src/pipeline/evaluate.py: mae, rmse, wape)
    -> MAE vs the deployed version's evaluation MAE (ratio; > threshold = degraded)

Used by the quality Lambda (quality_lambda.py) and its tests. evaluate.py
needs numpy, which the Lambda gets from the AWS-managed "AWS SDK for pandas"
layer, so the numbers are computed by exactly the code that scored the
model in the pipeline.
"""

from __future__ import annotations

from typing import Callable, Iterable

import capture
import evaluate as E
import ground_truth as G

# Thresholds, measured on real data (v2 model, docs/monitoring.md):
# 2,000 matched rows: the ratio's sampling spread for unchanged (September)
# traffic is sd 0.069 and its 99.9th percentile 1.241; with fewer rows the
# noise alone crosses any useful threshold (1,000 rows: p99.9 1.354).
MIN_MATCHED_ROWS = 2000
# 1.25 = MAE 25% worse than at evaluation. Unchanged traffic crossed it in
# 0.06% of 5,000 random 2,000-row samples (1.2: 0.4%).
MAE_RATIO_THRESHOLD = 1.25


def predictions(records: Iterable[dict]) -> tuple[list[dict], dict]:
    """(one {id, time, predicted} per usable request, counts).

    Usable = carries an inferenceId, holds exactly one feature row and got
    exactly one numeric prediction (an ID names one zone-hour, so a
    multi-row request can't be joined row by row).
    """
    out, counts = [], {"requests": 0, "without_id": 0, "unusable": 0}
    for record in records:
        counts["requests"] += 1
        rid = capture.inference_id(record)
        if not rid:
            counts["without_id"] += 1
            continue
        try:
            values = capture.response_values(record)
        except ValueError:
            values = []
        if len(capture.request_rows(record)) != 1 or len(values) != 1:
            counts["unusable"] += 1
            continue
        out.append({"id": rid, "time": record["eventMetadata"]["inferenceTime"], "predicted": values[0]})
    return out, counts


def join(preds: list[dict], load_month: Callable[[str], G.GroundTruth | None]) -> tuple[list[dict], dict]:
    """(matched rows, counts). One row per inference ID: a repeated ID (the
    same zone-hour forecast twice) counts once, its latest prediction kept.
    load_month returns None when a month has no ground truth (yet)."""
    latest: dict[str, dict] = {}
    for p in preds:
        if p["id"] not in latest or capture.parse_time(p["time"]) >= capture.parse_time(latest[p["id"]]["time"]):
            latest[p["id"]] = p
    counts = {"duplicates": len(preds) - len(latest), "bad_id": 0, "no_ground_truth": 0, "missing_months": []}
    months: dict[str, G.GroundTruth | None] = {}
    matched = []
    for rid, p in latest.items():
        try:
            zone, hour = G.parse_inference_id(rid)
        except G.BadInferenceId:
            counts["bad_id"] += 1
            continue
        month = G.month_of(hour)
        if month not in months:
            months[month] = load_month(month)
        truth = months[month]
        actual = truth.actual(zone, hour) if truth else None
        if actual is None:
            counts["no_ground_truth"] += 1
            continue
        matched.append({"id": rid, "zone": zone, "hour": hour.isoformat(), "actual": actual, "predicted": p["predicted"]})
    counts["missing_months"] = sorted(m for m, t in months.items() if t is None)
    return matched, counts


def score(matched: list[dict], evaluation_mae: float) -> dict:
    """The pipeline's metrics on the matched rows, and MAE vs evaluation."""
    actual = [m["actual"] for m in matched]
    predicted = [m["predicted"] for m in matched]
    mae = E.mae(actual, predicted)
    return {
        "mae": mae,
        "rmse": E.rmse(actual, predicted),
        "wape": E.wape(actual, predicted),
        "evaluation_mae": evaluation_mae,
        "mae_vs_evaluation": mae / evaluation_mae,
    }


def degraded(ratio: float, threshold: float = MAE_RATIO_THRESHOLD) -> bool:
    """Worse than allowed: the ratio exceeds the threshold (the alarm uses
    the same comparison, GreaterThanThreshold)."""
    return ratio > threshold
