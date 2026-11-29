"""How scripts/run_pipeline.py picks the MLflow App ARN (mocked AWS, no network).

Only the project's app (Terraform output) is used by default; another app
only via an explicit --mlflow-arn. Never an app found by listing the account.
"""

from types import SimpleNamespace
from unittest import mock

import pytest

import run_pipeline as R

OURS = "arn:aws:sagemaker:us-east-1:000000000000:mlflow-app/app-OURS"
OTHER = "arn:aws:sagemaker:us-east-1:000000000000:mlflow-app/app-OTHER"


def args(**kw):
    return SimpleNamespace(**{"no_mlflow": False, "mlflow_arn": None, **kw})


def sagemaker(status=None):
    sm = mock.MagicMock()
    if status is None:
        sm.describe_mlflow_app.side_effect = Exception("ResourceNotFound")
    else:
        sm.describe_mlflow_app.return_value = {"Status": status}
    return sm


def test_project_app_from_terraform_when_ready():
    with mock.patch.object(R, "mlflow_app_from_terraform", return_value=OURS):
        assert R.resolve_mlflow(args(), sagemaker(status="Created")) == OURS


def test_explicit_arn_is_used_without_aws_calls(capsys):
    sm = sagemaker()
    assert R.resolve_mlflow(args(mlflow_arn=OTHER), sm) == OTHER
    sm.describe_mlflow_app.assert_not_called()
    assert f"mlflow_fallback_app_arn={OTHER}" in capsys.readouterr().out


def test_no_mlflow_disables_tracking():
    sm = sagemaker()
    with mock.patch.object(R, "mlflow_app_from_terraform") as tf:
        assert R.resolve_mlflow(args(no_mlflow=True), sm) == "none"
    tf.assert_not_called()


@pytest.mark.parametrize("tf_arn, status", [("", None), (OURS, "Creating"), (OURS, "CreateFailed"), (OURS, None)])
def test_missing_or_unready_project_app_stops(tf_arn, status):
    """No silent fallback: stop with a message naming the options."""
    with mock.patch.object(R, "mlflow_app_from_terraform", return_value=tf_arn):
        with pytest.raises(SystemExit) as stop:
            R.resolve_mlflow(args(), sagemaker(status=status))
    message = str(stop.value)
    assert message.startswith("ERROR:")
    assert "Nothing was upserted or started" in message
    assert "--no-mlflow" in message and "--mlflow-arn" in message


def test_never_lists_other_apps_in_the_account():
    """Apps left in a recycled sandbox must never be picked up automatically."""
    sm = sagemaker(status="Creating")
    with mock.patch.object(R, "mlflow_app_from_terraform", return_value=OURS):
        with pytest.raises(SystemExit):
            R.resolve_mlflow(args(), sm)
    sm.list_mlflow_apps.assert_not_called()
    sm.get_paginator.assert_not_called()
    assert not hasattr(R, "find_fallback_app")


def test_main_stops_before_uploading_or_upserting():
    """When the app is unavailable, main() exits before any write to AWS."""
    session = mock.MagicMock()
    with mock.patch.object(R, "resolve", side_effect=lambda a: _fill(a)), \
         mock.patch("pipeline.make_session", return_value=session), \
         mock.patch.object(R, "mlflow_app_from_terraform", return_value=""), \
         mock.patch.object(R, "upload_code") as upload, \
         mock.patch.object(R, "build") as build:
        with pytest.raises(SystemExit):
            R.main([])
    upload.assert_not_called()
    build.assert_not_called()


def _fill(a):
    for attr in ("data_bucket", "artifacts_bucket", "role_arn", "model_package_group", "pipeline_name"):
        setattr(a, attr, attr)
    a.train_month, a.test_month, a.git_sha, a.region = "2026-08", "2026-09", "abc", "us-east-1"
