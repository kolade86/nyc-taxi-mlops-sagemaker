"""Deployment Lambda (src/deploy/deploy_endpoint.py) with botocore Stubber.

Every SageMaker call is stubbed with its exact expected parameters, and
assert_no_pending_responses() proves no call was skipped; Stubber also fails
on any call that wasn't queued, so "does nothing" really means no API calls
beyond the ones listed.
"""

import boto3
import pytest
from botocore.stub import ANY, Stubber

import deploy_endpoint as L

ACCOUNT = "000000000000"
GROUP = "nyc-taxi-mlops-dev-zone-demand"
ENDPOINT = "nyc-taxi-mlops-dev-zone-demand"
ROLE = f"arn:aws:iam::{ACCOUNT}:role/nyc-taxi-mlops-dev-sagemaker-execution"
CAPTURE = "s3://artifacts-bucket/datacapture/"
TS = "20261129-101500"


def package_arn(version):
    return f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model-package/{GROUP}/{version}"


def event(version=1, status="Approved", group=GROUP):
    return {
        "source": "aws.sagemaker",
        "detail-type": "SageMaker Model Package State Change",
        "resources": [package_arn(version)],
        "detail": {
            "ModelPackageGroupName": group,
            "ModelPackageVersion": version,
            "ModelPackageArn": package_arn(version),
            "ModelApprovalStatus": status,
        },
    }


@pytest.fixture
def sm(monkeypatch):
    monkeypatch.setenv("ENDPOINT_NAME", ENDPOINT)
    monkeypatch.setenv("MODEL_PACKAGE_GROUP", GROUP)
    monkeypatch.setenv("EXECUTION_ROLE_ARN", ROLE)
    monkeypatch.setenv("DATA_CAPTURE_S3_URI", CAPTURE)
    monkeypatch.setenv("INSTANCE_TYPE", "ml.m5.large")
    monkeypatch.setenv("INSTANCE_COUNT", "1")
    monkeypatch.setattr(L, "utc_timestamp", lambda: TS)
    client = boto3.client(
        "sagemaker", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x"
    )
    with Stubber(client) as stubber:
        yield client, stubber
        stubber.assert_no_pending_responses()


# ---- stub helpers ---------------------------------------------------------------


def no_endpoint(stubber):
    stubber.add_client_error(
        "describe_endpoint",
        service_error_code="ValidationException",
        service_message=f'Could not find endpoint "{ENDPOINT}".',
        expected_params={"EndpointName": ENDPOINT},
    )


def endpoint_serving(stubber, version, status="InService"):
    config = f"{ENDPOINT}-v{version}-20261128-090000"
    stubber.add_response(
        "describe_endpoint",
        {
            "EndpointName": ENDPOINT,
            "EndpointArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint/{ENDPOINT}",
            "EndpointConfigName": config,
            "EndpointStatus": status,
            "CreationTime": "2026-11-28T09:00:00Z",
            "LastModifiedTime": "2026-11-28T09:00:00Z",
        },
        {"EndpointName": ENDPOINT},
    )
    stubber.add_response(
        "describe_endpoint_config",
        {
            "EndpointConfigName": config,
            "EndpointConfigArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint-config/{config}",
            "ProductionVariants": [{"VariantName": "AllTraffic", "ModelName": f"{ENDPOINT}-v{version}"}],
            "CreationTime": "2026-11-28T09:00:00Z",
        },
        {"EndpointConfigName": config},
    )


def package_approved(stubber, version):
    stubber.add_response(
        "describe_model_package",
        {
            "ModelPackageName": GROUP,
            "ModelPackageGroupName": GROUP,
            "ModelPackageVersion": version,
            "ModelPackageArn": package_arn(version),
            "ModelPackageStatus": "Completed",
            "ModelApprovalStatus": "Approved",
            "CreationTime": "2026-11-28T09:00:00Z",
            "ModelPackageStatusDetails": {"ValidationStatuses": [], "ImageScanStatuses": []},
            "CustomerMetadataProperties": {"git_sha": "abc123", "mlflow_run_id": "run42"},
        },
        {"ModelPackageName": package_arn(version)},
    )


def model_missing_then_created(stubber, version):
    name = f"{ENDPOINT}-v{version}"
    stubber.add_client_error(
        "describe_model",
        service_error_code="ValidationException",
        service_message=f"Could not find model \"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model/{name}\".",
        expected_params={"ModelName": name},
    )
    stubber.add_response(
        "create_model",
        {"ModelArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model/{name}"},
        {
            "ModelName": name,
            "ExecutionRoleArn": ROLE,
            "Containers": [{"ModelPackageName": package_arn(version)}],
            "Tags": [
                {"Key": "ModelPackageArn", "Value": package_arn(version)},
                {"Key": "ModelPackageVersion", "Value": str(version)},
            ],
        },
    )


EXPECTED_CAPTURE = {
    "EnableCapture": True,
    "InitialSamplingPercentage": 100,
    "DestinationS3Uri": CAPTURE,
    "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}],
    "CaptureContentTypeHeader": {"CsvContentTypes": ["text/csv"]},
}


def config_created(stubber, version):
    name = f"{ENDPOINT}-v{version}-{TS}"
    stubber.add_response(
        "create_endpoint_config",
        {"EndpointConfigArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint-config/{name}"},
        {
            "EndpointConfigName": name,
            "ProductionVariants": [
                {
                    "VariantName": "AllTraffic",
                    "ModelName": f"{ENDPOINT}-v{version}",
                    "InstanceType": "ml.m5.large",
                    "InitialInstanceCount": 1,
                }
            ],
            "DataCaptureConfig": EXPECTED_CAPTURE,
            "Tags": [{"Key": "ModelPackageVersion", "Value": str(version)}],
        },
    )
    return name


# ---- tests ------------------------------------------------------------------------


def test_first_deployment_creates_model_config_and_endpoint(sm):
    client, stubber = sm
    no_endpoint(stubber)
    package_approved(stubber, 1)
    model_missing_then_created(stubber, 1)
    config = config_created(stubber, 1)
    stubber.add_response(
        "create_endpoint",
        {"EndpointArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint/{ENDPOINT}"},
        {"EndpointName": ENDPOINT, "EndpointConfigName": config, "Tags": ANY},
    )
    result = L.handler(event(1), sm=client)
    assert result == {"action": "created", "endpoint": ENDPOINT, "config": config, "model": f"{ENDPOINT}-v1"}


def test_second_version_updates_the_endpoint(sm):
    client, stubber = sm
    endpoint_serving(stubber, version=1)
    package_approved(stubber, 2)
    model_missing_then_created(stubber, 2)
    config = config_created(stubber, 2)
    stubber.add_response("update_endpoint", {"EndpointArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint/{ENDPOINT}"}, {"EndpointName": ENDPOINT, "EndpointConfigName": config})
    result = L.handler(event(2), sm=client)
    assert result["action"] == "updated" and result["model"] == f"{ENDPOINT}-v2"


def test_repeated_event_for_deployed_version_does_nothing(sm):
    client, stubber = sm
    endpoint_serving(stubber, version=2)  # only the two describe calls; any create/update would fail
    assert L.handler(event(2), sm=client) == {"action": "none", "endpoint": ENDPOINT, "model": f"{ENDPOINT}-v2"}


def test_repeated_event_during_rollout_does_nothing(sm):
    client, stubber = sm
    endpoint_serving(stubber, version=2, status="Updating")
    assert L.handler(event(2), sm=client)["action"] == "none"


@pytest.mark.parametrize("status", ["PendingManualApproval", "Rejected"])
def test_non_approved_events_are_ignored(sm, status):
    client, _ = sm  # no stubbed responses: any API call would raise
    assert L.handler(event(3, status=status), sm=client) == {"action": "ignored"}


def test_other_group_is_ignored(sm):
    client, _ = sm
    assert L.handler(event(1, group="someone-elses-group"), sm=client) == {"action": "ignored"}


def test_endpoint_busy_with_another_version_raises_for_retry(sm):
    client, stubber = sm
    endpoint_serving(stubber, version=1, status="Updating")
    with pytest.raises(RuntimeError, match="Updating"):
        L.handler(event(2), sm=client)


def test_failed_endpoint_raises(sm):
    client, stubber = sm
    endpoint_serving(stubber, version=2, status="Failed")
    with pytest.raises(RuntimeError, match="Failed"):
        L.handler(event(2), sm=client)


def test_package_not_approved_in_registry_is_not_deployed(sm):
    """The event says Approved but the Registry says otherwise: don't deploy."""
    client, stubber = sm
    no_endpoint(stubber)
    stubber.add_response(
        "describe_model_package",
        {
            "ModelPackageName": GROUP,
            "ModelPackageGroupName": GROUP,
            "ModelPackageArn": package_arn(4),
            "ModelPackageStatus": "Completed",
            "ModelApprovalStatus": "Rejected",
            "CreationTime": "2026-11-28T09:00:00Z",
            "ModelPackageStatusDetails": {"ValidationStatuses": [], "ImageScanStatuses": []},
        },
        {"ModelPackageName": package_arn(4)},
    )
    with pytest.raises(RuntimeError, match="Rejected"):
        L.handler(event(4), sm=client)


def test_existing_model_is_reused_after_partial_failure(sm):
    client, stubber = sm
    no_endpoint(stubber)
    package_approved(stubber, 1)
    stubber.add_response(
        "describe_model",
        {
            "ModelName": f"{ENDPOINT}-v1",
            "ModelArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model/{ENDPOINT}-v1",
            "CreationTime": "2026-11-28T09:00:00Z",
            "ExecutionRoleArn": ROLE,
        },
        {"ModelName": f"{ENDPOINT}-v1"},
    )
    config = config_created(stubber, 1)
    stubber.add_response("create_endpoint", {"EndpointArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint/{ENDPOINT}"}, {"EndpointName": ENDPOINT, "EndpointConfigName": config, "Tags": ANY})
    assert L.handler(event(1), sm=client)["action"] == "created"


def test_data_capture_config_captures_everything():
    config = L.data_capture_config(CAPTURE)
    assert config == EXPECTED_CAPTURE
