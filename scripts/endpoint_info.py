"""Shared helpers for the deployment scripts: names and what the endpoint serves.

Names come from terraform output (see tf_output.py; TERRAFORM_BIN overrides
the binary) unless given as flags. All calls here are read-only.
"""

from __future__ import annotations

import os
import re

from botocore.exceptions import ClientError

VERSION_IN_MODEL = re.compile(r"-v(\d+)$")


def region(value: str | None = None) -> str:
    return value or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"


def from_terraform(value: str | None, output: str) -> str:
    if value:
        return value
    from tf_output import terraform_output

    return terraform_output(output)


def version_of(model_name: str) -> int | None:
    """'<endpoint>-v3' -> 3 (the deployment Lambda's naming)."""
    match = VERSION_IN_MODEL.search(model_name or "")
    return int(match.group(1)) if match else None


def deployed(sm, endpoint: str) -> dict | None:
    """Status, config, model and version of the endpoint, or None if it doesn't exist."""
    try:
        ep = sm.describe_endpoint(EndpointName=endpoint)
    except ClientError as error:
        if "Could not find" in error.response["Error"].get("Message", ""):
            return None
        raise
    config = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
    model = config["ProductionVariants"][0]["ModelName"]
    return {
        "status": ep["EndpointStatus"],
        "config": ep["EndpointConfigName"],
        "model": model,
        "version": version_of(model),
        "failure_reason": ep.get("FailureReason"),
        "capture": (ep.get("DataCaptureConfig") or {}).get("EnableCapture"),
    }
