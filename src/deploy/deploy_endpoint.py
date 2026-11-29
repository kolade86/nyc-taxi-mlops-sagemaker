"""Deploy an approved model version to the SageMaker endpoint (AWS Lambda).

Triggered by EventBridge when a version in the project's model package group
changes to ModelApprovalStatus = Approved:

    approve in the Registry -> EventBridge rule -> this Lambda
        1. check the event and re-read the package (Approved, our group?)
        2. already serving this version? -> do nothing
        3. create the model  <endpoint>-v<version>        (if missing)
        4. create the config <endpoint>-v<version>-<UTC timestamp>
           ml.m5.large x1, data capture 100% of requests and responses
        5. create the endpoint, or update it to the new config

Idempotent: a repeated event for the version already deployed changes
nothing. Every decision is logged. Errors are raised, so the invocation fails,
EventBridge/Lambda retry it, and the CloudWatch alarm on Lambda errors emails
the alerts topic.

Configuration (environment variables, set by Terraform):
    ENDPOINT_NAME            <project>-dev-zone-demand
    MODEL_PACKAGE_GROUP      <project>-dev-zone-demand
    EXECUTION_ROLE_ARN       SageMaker execution role (models run as this)
    DATA_CAPTURE_S3_URI      s3://<artifacts>/datacapture/
    INSTANCE_TYPE            ml.m5.large
    INSTANCE_COUNT           1
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

VARIANT_NAME = "AllTraffic"
_sagemaker = None


def sagemaker_client():
    global _sagemaker
    if _sagemaker is None:
        _sagemaker = boto3.client("sagemaker")
    return _sagemaker


def log(decision: str, **details) -> None:
    """One JSON line per decision, easy to read and to query in Logs Insights."""
    logger.info(json.dumps({"decision": decision, **details}, default=str))


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def model_name(endpoint: str, version: int) -> str:
    return f"{endpoint}-v{version}"


def config_name(endpoint: str, version: int) -> str:
    return f"{endpoint}-v{version}-{utc_timestamp()}"


def is_not_found(error: ClientError) -> bool:
    """SageMaker reports a missing endpoint/model/config as ValidationException."""
    code = error.response["Error"]["Code"]
    message = error.response["Error"].get("Message", "")
    return code in ("ValidationException", "ResourceNotFound") and (
        "Could not find" in message or "does not exist" in message or "not found" in message.lower()
    )


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def parse_event(event: dict) -> dict | None:
    """The fields we need from the EventBridge event, or None to ignore it."""
    detail = event.get("detail") or {}
    status = detail.get("ModelApprovalStatus")
    group = detail.get("ModelPackageGroupName")
    if status != "Approved":
        log("ignored: not an approval", status=status, group=group)
        return None
    if group != os.environ["MODEL_PACKAGE_GROUP"]:
        log("ignored: other model package group", group=group)
        return None
    return {
        "arn": detail["ModelPackageArn"],
        "version": int(detail["ModelPackageVersion"]),
        "group": group,
    }


def check_package(sm, package: dict) -> dict:
    """Re-read the package: the Registry, not the event, is the source of truth."""
    described = sm.describe_model_package(ModelPackageName=package["arn"])
    status = described["ModelApprovalStatus"]
    if status != "Approved" or described["ModelPackageGroupName"] != package["group"]:
        raise RuntimeError(f"Package {package['arn']} is {status} in {described['ModelPackageGroupName']}; not deploying")
    meta = described.get("CustomerMetadataProperties", {})
    log(
        "package checked",
        arn=package["arn"],
        version=package["version"],
        git_sha=meta.get("git_sha"),
        mlflow_run_id=meta.get("mlflow_run_id"),
    )
    return described


def current_deployment(sm, endpoint: str) -> dict | None:
    """{'status', 'config', 'model'} of the endpoint, or None if it doesn't exist.

    EndpointConfigName is the config being deployed, also while the endpoint
    is still Creating or Updating, so a repeated event during a rollout is
    recognised as already handled.
    """
    try:
        ep = sm.describe_endpoint(EndpointName=endpoint)
    except ClientError as error:
        if is_not_found(error):
            return None
        raise
    config = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
    model = config["ProductionVariants"][0]["ModelName"]
    return {"status": ep["EndpointStatus"], "config": ep["EndpointConfigName"], "model": model}


def ensure_model(sm, name: str, package_arn: str, role_arn: str, version: int) -> None:
    """Create the SageMaker model from the package, unless it already exists
    (e.g. an earlier attempt failed after this point)."""
    try:
        sm.describe_model(ModelName=name)
        log("model exists, reusing", model=name)
        return
    except ClientError as error:
        if not is_not_found(error):
            raise
    sm.create_model(
        ModelName=name,
        ExecutionRoleArn=role_arn,
        Containers=[{"ModelPackageName": package_arn}],
        Tags=[
            {"Key": "ModelPackageArn", "Value": package_arn},
            {"Key": "ModelPackageVersion", "Value": str(version)},
        ],
    )
    log("model created", model=name, package=package_arn)


def data_capture_config(destination: str) -> dict:
    """Capture every request and response (the stage 6 drift check reads them)."""
    return {
        "EnableCapture": True,
        "InitialSamplingPercentage": 100,
        "DestinationS3Uri": destination,
        "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}],
        "CaptureContentTypeHeader": {"CsvContentTypes": ["text/csv"]},
    }


def create_config(sm, name: str, model: str, version: int) -> None:
    sm.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[
            {
                "VariantName": VARIANT_NAME,
                "ModelName": model,
                "InstanceType": os.environ.get("INSTANCE_TYPE", "ml.m5.large"),
                "InitialInstanceCount": int(os.environ.get("INSTANCE_COUNT", "1")),
            }
        ],
        DataCaptureConfig=data_capture_config(os.environ["DATA_CAPTURE_S3_URI"]),
        Tags=[{"Key": "ModelPackageVersion", "Value": str(version)}],
    )
    log("endpoint config created", config=name, model=model)


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


def handler(event, context=None, sm=None) -> dict:
    sm = sm or sagemaker_client()
    log("event received", detail_type=event.get("detail-type"), resources=event.get("resources"))

    package = parse_event(event)
    if package is None:
        return {"action": "ignored"}

    endpoint = os.environ["ENDPOINT_NAME"]
    model = model_name(endpoint, package["version"])

    current = current_deployment(sm, endpoint)
    if current and current["status"] == "Failed":
        raise RuntimeError(
            f"Endpoint {endpoint} is Failed (config {current['config']}); delete it "
            "(scripts/delete_endpoint.py) and approve again, or fix and re-send the event"
        )
    if current and current["model"] == model:
        log(
            "nothing to do: version already deployed",
            endpoint=endpoint, model=model, status=current["status"], config=current["config"],
        )
        return {"action": "none", "endpoint": endpoint, "model": model}
    if current and current["status"] != "InService":
        # UpdateEndpoint is only allowed on an InService endpoint. Fail, so the
        # event is retried and, if it keeps failing, the alarm fires.
        raise RuntimeError(
            f"Endpoint {endpoint} is {current['status']} (deploying {current['model']}); "
            f"cannot switch to {model} now"
        )

    check_package(sm, package)
    ensure_model(sm, model, package["arn"], os.environ["EXECUTION_ROLE_ARN"], package["version"])
    config = config_name(endpoint, package["version"])
    create_config(sm, config, model, package["version"])

    if current is None:
        sm.create_endpoint(
            EndpointName=endpoint,
            EndpointConfigName=config,
            Tags=[{"Key": "ModelPackageGroup", "Value": package["group"]}],
        )
        log("endpoint creating", endpoint=endpoint, config=config, model=model)
        action = "created"
    else:
        sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config)
        log("endpoint updating", endpoint=endpoint, config=config, model=model, previous_model=current["model"])
        action = "updated"
    return {"action": action, "endpoint": endpoint, "config": config, "model": model}
