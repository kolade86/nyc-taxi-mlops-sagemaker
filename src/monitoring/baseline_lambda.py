"""Build the drift baseline when the endpoint starts serving a version (AWS Lambda).

Triggered by EventBridge on "SageMaker Endpoint State Change" for our
endpoint with status InService, which SageMaker emits after every create
and every update (and after a rolled-back update, back on the old version):

    endpoint InService -> EventBridge rule -> this Lambda
        1. ignore events for other endpoints or other states
        2. re-read the endpoint: the API, not the event, says what is served
           now; if it's no longer InService, stop (its next InService event
           comes back here)
        3. trace the served model to its package and pipeline run
           (baseline.resolve_source; any mismatch raises)
        4. baseline for that version exists? -> do nothing
           otherwise build it from that run's features (baseline.ensure_baseline)

Idempotent: repeated events, or a rollback to a version that already has a
baseline, change nothing. Every decision is one JSON log line. Errors are
raised: the invocation fails, Lambda retries it twice, and the alarm on this
function's errors emails the alerts topic. scripts/setup_drift_baseline.py
is the manual fallback.

Configuration (environment variables, set by Terraform):
    ENDPOINT_NAME          <project>-dev-zone-demand
    MODEL_PACKAGE_GROUP    <project>-dev-zone-demand
    ARTIFACTS_BUCKET       <project>-dev-<account>-artifacts
    BASELINE_PREFIX        monitoring/baseline/
"""

from __future__ import annotations

import json
import logging
import os

import boto3
from botocore.exceptions import ClientError

import baseline as B

logger = logging.getLogger()
logger.setLevel(logging.INFO)

_clients: dict = {}


def client(name: str):
    if name not in _clients:
        _clients[name] = boto3.client(name)
    return _clients[name]


def log(decision: str, **details) -> None:
    """One JSON line per decision, easy to read and to query in Logs Insights."""
    logger.info(json.dumps({"decision": decision, **details}, default=str))


def in_service(status: str | None) -> bool:
    """The event says IN_SERVICE (AWS's sample event); the API says InService."""
    return (status or "").replace("_", "").lower() == "inservice"


def handler(event, context=None, s3=None, sm=None) -> dict:
    s3, sm = s3 or client("s3"), sm or client("sagemaker")
    endpoint = os.environ["ENDPOINT_NAME"]
    detail = (event or {}).get("detail") or {}
    log("event received", detail_type=(event or {}).get("detail-type"), endpoint=detail.get("EndpointName"),
        status=detail.get("EndpointStatus"), config=detail.get("EndpointConfigName"))

    if detail.get("EndpointName") != endpoint:
        log("ignored: other endpoint", endpoint=detail.get("EndpointName"), expected=endpoint)
        return {"action": "ignored"}
    if not in_service(detail.get("EndpointStatus")):
        log("ignored: not InService", status=detail.get("EndpointStatus"))
        return {"action": "ignored"}

    try:
        source = B.resolve_source(sm, endpoint, os.environ["MODEL_PACKAGE_GROUP"], os.environ["ARTIFACTS_BUCKET"])
    except ClientError as error:
        if "Could not find" in error.response["Error"].get("Message", ""):
            log("ignored: endpoint no longer exists", endpoint=endpoint)
            return {"action": "ignored"}
        raise

    if source["status"] != "InService":
        log("ignored: endpoint is no longer InService", status=source["status"], config=source["config"])
        return {"action": "ignored"}
    if detail.get("EndpointConfigName") and detail["EndpointConfigName"] != source["config"]:
        # The endpoint moved on after the event; the baseline must match what
        # it serves now (that config's own event is idempotent after this)
        log("endpoint config changed since the event; using the current one",
            event_config=detail["EndpointConfigName"], current_config=source["config"])
    log("deployed version resolved", version=source["version"], model=source["model"],
        package=source["package_arn"], run=source["run_prefix"])

    result = B.ensure_baseline(s3, source, os.environ["ARTIFACTS_BUCKET"],
                               os.environ.get("BASELINE_PREFIX", B.DEFAULT_PREFIX), log=log)
    result.pop("baseline", None)
    return result
