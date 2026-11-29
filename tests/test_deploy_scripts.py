"""Helpers in the deployment scripts (no AWS)."""

import pandas as pd
import pytest

import approve_model as A
import delete_endpoint as D
import endpoint_info as I
import invoke_endpoint as V

EP = "nyc-taxi-mlops-dev-zone-demand"


def test_version_from_model_name():
    assert I.version_of(f"{EP}-v3") == 3
    assert I.version_of(f"{EP}-v12") == 12
    assert I.version_of("something-else") is None


def test_cleanup_matches_only_this_projects_names():
    configs, models = D.ours(EP)
    assert configs.match(f"{EP}-v3-20261129-101500")
    assert models.match(f"{EP}-v3")
    for other in (f"{EP}", f"{EP}-v3-extra", f"x{EP}-v3", f"{EP}-v3-2026", "other-zone-demand-v1", f"{EP}-mlflow"):
        assert not models.match(other), other
        assert not configs.match(other), other


def test_payload_is_features_only_in_file_order_without_header():
    rows = pd.DataFrame(
        {"pickup_hour": ["2026-09-01 00:00:00"], "trips": [7], "hour_of_day": [0], "day_of_week": [1],
         "is_weekend": [0], "PULocationID": [132], "lag_24h": [5.0], "lag_168h": [6.0], "rolling_mean_7d": [5.5]}
    )
    assert V.payload(rows) == "0,1,0,132,5.0,6.0,5.5\n"


@pytest.mark.parametrize("body", ["1.5,2.25,0.1", "1.5\n2.25\n0.1\n", "1.5, 2.25,\n0.1"])
def test_parse_predictions(body):
    assert V.parse_predictions(body) == [1.5, 2.25, 0.1]


def test_pick_latest_pending_or_requested_version():
    versions = [  # newest first, as listed
        {"ModelPackageVersion": 3, "ModelApprovalStatus": "Rejected", "ModelPackageArn": "a3"},
        {"ModelPackageVersion": 2, "ModelApprovalStatus": "PendingManualApproval", "ModelPackageArn": "a2"},
        {"ModelPackageVersion": 1, "ModelApprovalStatus": "PendingManualApproval", "ModelPackageArn": "a1"},
    ]
    assert A.pick(versions, None)["ModelPackageVersion"] == 2
    assert A.pick(versions, 1)["ModelPackageVersion"] == 1
    with pytest.raises(SystemExit):
        A.pick(versions, 9)
    with pytest.raises(SystemExit):
        A.pick([versions[0]], None)
