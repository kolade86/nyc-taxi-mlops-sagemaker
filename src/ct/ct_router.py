"""Continuous training, step 1: route a newly landed month (AWS Lambda).

    s3://<data>/raw/yellow/year=YYYY/month=MM/<file>  (Object Created)
      -> EventBridge rule -> this Lambda
           1. the key must be a month listed in config/data.yaml and the
              manifest, at the manifest's key, with the manifest's size
           2. the month rule (months.py) decides: pipeline, process only, or reject
           3. a pipeline run also needs its train months in raw/ already;
              if one isn't there, the month is only processed (logged)
           4. start the Step Functions flow, named "month-YYYY-MM"

Idempotent: one flow per month. If an execution with that name exists, the
event is a duplicate (the same month arriving twice) and is ignored;
StartExecution itself refuses a second execution with the same name, so two
events at the same moment can't start two runs either.

Every decision is one JSON log line. Rejections (unknown files, wrong size)
are logged, not raised. AWS errors raise, so the invocation fails and the
error alarm emails the alerts topic.

The month list and rule come from ct_config.json, rendered by Terraform
from config/data.yaml and config/data-manifest.json (the same files
run_pipeline.py and ingest_data.py read).

Configuration (environment variables, set by Terraform):
    DATA_BUCKET          <project>-dev-<account>-data
    STATE_MACHINE_ARN    the continuous-training flow
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

import months

logger = logging.getLogger()
logger.setLevel(logging.INFO)

CONFIG_PATH = Path(__file__).with_name("ct_config.json")
_clients: dict = {}


def client(name: str):
    if name not in _clients:
        _clients[name] = boto3.client(name)
    return _clients[name]


def log(decision: str, **details) -> None:
    logger.info(json.dumps({"decision": decision, **details}, default=str))


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text())


def execution_name(month: str) -> str:
    return f"month-{month}"


def execution_arn(state_machine_arn: str, name: str) -> str:
    """arn:aws:states:r:a:stateMachine:<sm> -> arn:aws:states:r:a:execution:<sm>:<name>"""
    return state_machine_arn.replace(":stateMachine:", ":execution:", 1) + f":{name}"


def exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as error:
        if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def already_started(sfn, arn: str) -> bool:
    try:
        sfn.describe_execution(executionArn=arn)
        return True
    except ClientError as error:
        if error.response["Error"]["Code"] == "ExecutionDoesNotExist":
            return False
        raise


def flow_input(planned: dict, key: str) -> dict:
    """The execution input: deterministic (no timestamps), so a repeated
    StartExecution for the same month is recognised as the same request."""
    pipeline = planned["action"] == "pipeline"
    return {
        "month": planned["month"],
        "action": planned["action"],
        "reason": planned["reason"],
        "glue_months": ",".join(planned["glue_months"]),
        "start_pipeline": pipeline,
        "train_month": ",".join(planned["train_months"]) if pipeline else "",
        "test_month": planned["test_month"] if pipeline else "",
        "source_key": key,
    }


def handler(event, context=None, s3=None, sfn=None, cfg=None) -> dict:
    s3, sfn = s3 or client("s3"), sfn or client("stepfunctions")
    cfg = cfg or load_config()
    bucket = os.environ["DATA_BUCKET"]
    detail = (event or {}).get("detail") or {}
    key = (detail.get("object") or {}).get("key", "")
    size = (detail.get("object") or {}).get("size")
    log("event received", detail_type=(event or {}).get("detail-type"),
        bucket=(detail.get("bucket") or {}).get("name"), key=key, size=size)

    if (detail.get("bucket") or {}).get("name") != bucket:
        log("ignored: other bucket", expected=bucket)
        return {"action": "ignored"}
    month = months.month_of_key(key)
    if month is None:
        log("ignored: not a monthly trip file", key=key)
        return {"action": "ignored"}
    info = cfg["months"].get(month)
    if info is None or info.get("s3_key") != key:
        log("rejected: not a month in the manifest", month=month, key=key,
            expected_key=(info or {}).get("s3_key"))
        return {"action": "rejected", "month": month}
    if size is not None and int(size) != int(info["size_bytes"]):
        log("rejected: size differs from the manifest", month=month, size=size, expected=info["size_bytes"])
        return {"action": "rejected", "month": month}

    planned = months.plan(month, cfg)
    log("planned", **planned)
    if planned["action"] == "reject":
        return {"action": "rejected", "month": month}

    if planned["action"] == "pipeline":
        missing = [m for m in planned["train_months"] if not exists(s3, bucket, cfg["months"][m]["s3_key"])]
        if missing:
            # e.g. a session that held a train month back (ingest_data.py --hold-back)
            planned = {"month": month, "action": "process", "glue_months": [month],
                       "reason": f"train month(s) {', '.join(missing)} not in s3://{bucket}/raw/yellow/: "
                                 "processed only, no pipeline run"}
            log("train months missing from raw/: process only", **planned)

    name = execution_name(month)
    arn = execution_arn(os.environ["STATE_MACHINE_ARN"], name)
    if already_started(sfn, arn):
        log("ignored: this month already has a flow (duplicate event)", month=month, execution=arn)
        return {"action": "duplicate", "month": month, "execution": arn}
    try:
        started = sfn.start_execution(stateMachineArn=os.environ["STATE_MACHINE_ARN"], name=name,
                                      input=json.dumps(flow_input(planned, key)))
    except ClientError as error:
        if error.response["Error"]["Code"] == "ExecutionAlreadyExists":
            log("ignored: this month already has a flow (started concurrently)", month=month, execution=arn)
            return {"action": "duplicate", "month": month, "execution": arn}
        raise
    log("flow started", month=month, execution=started["executionArn"], action=planned["action"])
    return {"action": "started", "month": month, "execution": started["executionArn"], "plan": planned["action"]}
