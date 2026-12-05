"""Reading the endpoint's data capture files: shared by the drift check and
the model-quality check (pure Python, standard library; boto3 clients are
passed in).

SageMaker writes one JSON Lines file per batch of requests under

    s3://<artifacts>/datacapture/<endpoint>/AllTraffic/YYYY/MM/DD/HH/<...>.jsonl

(UTC hour of capture). Each line is one request:

    {"captureData": {"endpointInput":  {"data": "<CSV rows>", "encoding": "CSV" | "BASE64", ...},
                     "endpointOutput": {"data": "<predictions>", ...}},
     "eventMetadata": {"eventId": "...", "inferenceId": "<InvokeEndpoint InferenceId>",
                       "inferenceTime": "2026-11-29T17:03:53Z"},
     "eventVersion": "0"}

inferenceId is present only when the caller passed InferenceId to
InvokeEndpoint (send_traffic.py and invoke_endpoint.py do).
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Iterator


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def window(event: dict, now: datetime) -> tuple[datetime, datetime]:
    """[start, end) from an event: {"start", "end"}, or {"hours"} ending at
    {"end"} or now. Default: the hour before now."""
    if event.get("start") and event.get("end"):
        start, end = parse_time(event["start"]), parse_time(event["end"])
    else:
        end = parse_time(event["end"]) if event.get("end") else now
        start = end - timedelta(hours=float(event.get("hours", 1)))
    if start >= end:
        raise ValueError(f"empty window: {start} .. {end}")
    return start, end


def hour_prefixes(base: str, start: datetime, end: datetime) -> list[str]:
    """Capture files live under <base><YYYY>/<MM>/<DD>/<HH>/ (UTC hour of capture)."""
    prefixes, hour = [], start.replace(minute=0, second=0, microsecond=0)
    while hour < end:
        prefixes.append(f"{base}{hour:%Y/%m/%d/%H}/")
        hour += timedelta(hours=1)
    return prefixes


def _text(data: dict) -> str:
    text = data.get("data", "")
    if data.get("encoding") == "BASE64":
        text = base64.b64decode(text).decode("utf-8")
    return text


def request_rows(record: dict) -> list[str]:
    """CSV lines of one captured request (one request may hold several rows)."""
    return [line for line in _text(record["captureData"]["endpointInput"]).splitlines() if line.strip()]


def response_values(record: dict) -> list[float]:
    """Predictions of one captured response (built-in XGBoost: comma- or
    newline-separated numbers). Raises ValueError if any isn't a number."""
    output = record["captureData"].get("endpointOutput") or {}
    return [float(x) for x in re.split(r"[,\s]+", _text(output).strip()) if x]


def inference_id(record: dict) -> str | None:
    return (record.get("eventMetadata") or {}).get("inferenceId")


def records(s3, bucket: str, prefixes: list[str], start: datetime, end: datetime) -> Iterator[dict]:
    """Captured requests whose inferenceTime is in [start, end)."""
    paginator = s3.get_paginator("list_objects_v2")
    for prefix in prefixes:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read().decode("utf-8")
                for line in body.splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if start <= parse_time(record["eventMetadata"]["inferenceTime"]) < end:
                        yield record
