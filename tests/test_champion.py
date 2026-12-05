"""Champion-challenger evaluation (src/pipeline/evaluate.py): finding the
champion, scoring it on the same test rows, the gate decisions at their
boundaries, the Fail messages, and the related script changes. Fake
SageMaker/S3 clients; tiny XGBoost models trained on the fly.
"""

import json
import shutil
import tarfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

import evaluate as E
import run_pipeline as RP
import send_traffic as T

GROUP = "nyc-taxi-mlops-dev-zone-demand"
ARN = f"arn:aws:sagemaker:us-east-1:000000000000:model-package/{GROUP}"


# ---- models and test rows -----------------------------------------------------------


def test_rows(n=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "pickup_hour": pd.date_range("2026-09-01", periods=n, freq="h"),
        "trips": rng.poisson(8, n),
        "hour_of_day": np.arange(n) % 24,
        "day_of_week": (np.arange(n) // 24) % 7,
        "is_weekend": 0,
        "PULocationID": 1 + np.arange(n) % 5,
        "lag_24h": rng.poisson(8, n),
        "lag_168h": rng.poisson(8, n),
        "rolling_mean_7d": 8.0,
    })


def model_tarball(path, test, rounds, depth=2):
    import xgboost as xgb

    features = test.drop(columns=["pickup_hour", "trips"]).to_numpy(float)
    booster = xgb.train({"objective": "count:poisson", "max_depth": depth, "seed": 0},
                        xgb.DMatrix(features, label=test["trips"]), num_boost_round=rounds)
    path.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path / "xgboost-model"))
    with tarfile.open(path / "model.tar.gz", "w:gz") as tar:
        tar.add(path / "xgboost-model", arcname="xgboost-model")
    (path / "xgboost-model").unlink()
    return path / "model.tar.gz"


class FakeS3:
    def __init__(self, files):
        self.files, self.downloads = files, []  # {"s3://...": local path}

    def download_file(self, bucket, key, dest):
        uri = f"s3://{bucket}/{key}"
        self.downloads.append(uri)
        shutil.copy(self.files[uri], dest)


class FakeSageMaker:
    def __init__(self, packages, fail=None):
        self.packages, self.fail, self.calls = packages, fail, []  # [{"version", "status", "model_data"}]

    def get_paginator(self, name):
        assert name == "list_model_packages"
        sm = self

        class Paginator:
            def paginate(self, ModelPackageGroupName, ModelApprovalStatus):
                sm.calls.append(("list", ModelPackageGroupName, ModelApprovalStatus))
                if sm.fail:
                    raise sm.fail
                matching = [p for p in sm.packages if p["status"] == ModelApprovalStatus]
                for i in range(0, max(len(matching), 1), 2):  # pages of 2
                    yield {"ModelPackageSummaryList": [
                        {"ModelPackageArn": f"{ARN}/{p['version']}", "ModelPackageVersion": p["version"],
                         "ModelApprovalStatus": p["status"]} for p in matching[i:i + 2]]}

        return Paginator()

    def describe_model_package(self, ModelPackageName):
        version = int(ModelPackageName.rsplit("/", 1)[1])
        self.calls.append(("describe", version))
        p = next(p for p in self.packages if p["version"] == version)
        return {"ModelPackageArn": ModelPackageName, "ModelPackageVersion": version,
                "InferenceSpecification": {"Containers": [{"ModelDataUrl": p["model_data"]}]},
                "CustomerMetadataProperties": {"git_sha": f"sha{version}"}}


@pytest.fixture
def job(tmp_path):
    """Challenger (5 rounds), a weaker and a stronger champion candidate, test.csv."""
    test = test_rows()
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    test.to_csv(test_dir / "test.csv", index=False)
    files = {
        "s3://art/pipeline/x/exec1/models/m/model.tar.gz": model_tarball(tmp_path / "c1", test, rounds=1),
        "s3://art/pipeline/x/exec2/models/m/model.tar.gz": model_tarball(tmp_path / "c2", test, rounds=5),
        "s3://art/pipeline/x/exec3/models/m/model.tar.gz": model_tarball(tmp_path / "c3", test, rounds=40, depth=4),
    }
    model_tarball(tmp_path / "challenger", test, rounds=5)  # identical to exec2's model
    return {"tmp": tmp_path, "test": test, "files": files}


def argv(job, group=GROUP, min_champion=0.0, min_improvement=-10.0):
    t = job["tmp"]
    return ["--model-dir", str(t / "challenger"), "--test-dir", str(t / "test"), "--output-dir", str(t / "out"),
            "--min-improvement", str(min_improvement), "--min-champion-improvement", str(min_champion),
            "--model-package-group", group, "--region", "us-east-1", "--mlflow-tracking-arn", "none"]


def packages(*specs):
    return [{"version": v, "status": s, "model_data": f"s3://art/pipeline/x/exec{e}/models/m/model.tar.gz"}
            for v, s, e in specs]


# ---- finding the champion -----------------------------------------------------------


def test_champion_is_the_latest_approved_version():
    sm = FakeSageMaker(packages((1, "Approved", 1), (2, "Approved", 2), (3, "Rejected", 3),
                                (4, "PendingManualApproval", 3), (5, "Approved", 3)))
    champion = E.find_champion(sm, GROUP)
    assert champion == {"version": 5, "arn": f"{ARN}/5", "git_sha": "sha5",
                        "model_data": "s3://art/pipeline/x/exec3/models/m/model.tar.gz"}
    assert ("list", GROUP, "Approved") in sm.calls  # only Approved versions are listed


def test_no_approved_version_means_no_champion():
    assert E.find_champion(FakeSageMaker(packages((1, "Rejected", 1), (2, "PendingManualApproval", 2))), GROUP) is None
    assert E.find_champion(FakeSageMaker([]), GROUP) is None


def test_champion_is_scored_on_the_same_rows(job):
    sm, s3 = FakeSageMaker(packages((1, "Approved", 1), (2, "Approved", 3))), FakeS3(job["files"])
    report = E.main(argv(job), clients=(sm, s3))
    champion = report["champion"]
    assert champion["version"] == 2 and champion["status"] == "found"
    assert s3.downloads == ["s3://art/pipeline/x/exec3/models/m/model.tar.gz"]
    # same rows, same functions: recompute independently from the champion's model
    booster = E.load_booster(str(job["tmp"] / "c3"))
    expected = E.all_metrics(job["test"]["trips"], E.predict(booster, job["test"]))
    assert champion["metrics"] == pytest.approx(expected)
    saved = json.loads((job["tmp"] / "out" / "evaluation.json").read_text())
    assert saved["champion"]["version"] == 2 and "champion_gate" in saved and "registry_metadata" in saved


def test_no_champion_falls_back_to_the_baseline_gate(job):
    report = E.main(argv(job), clients=(FakeSageMaker([]), FakeS3({})))
    assert report["champion"] == {"version": 0, "status": f"none: no Approved version in {GROUP}"}
    gate = report["champion_gate"]
    assert gate["applied"] is False and gate["passed"] is True and gate["improvement_mae"] == 0.0
    assert gate["decision"] == "no champion: baseline gate only"
    assert "baseline gate alone decides" in gate["message"]
    assert report["registry_metadata"]["champion_version"] == "none"
    assert report["registry_metadata"]["champion_gate"] == "no champion: baseline gate only"


def test_lookup_errors_fail_the_step(job):
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "ListModelPackages")
    with pytest.raises(ClientError):
        E.main(argv(job), clients=(FakeSageMaker([], fail=denied), FakeS3({})))


def test_retrain_with_identical_model_ties_and_passes(job):
    """The champion was trained on the same data with the same code."""
    sm = FakeSageMaker(packages((1, "Approved", 2)))
    report = E.main(argv(job), clients=(sm, FakeS3(job["files"])))
    gate = report["champion_gate"]
    assert gate["decision"] == "tie" and gate["improvement_mae"] == 0.0 and gate["passed"] is True
    assert report["regression_metrics"]["mae"]["value"] == report["champion"]["metrics"]["mae"]
    assert gate["message"].startswith("Champion gate passed (tie)") and "equal" in gate["message"]
    assert report["registry_metadata"] == {
        "champion_version": "1", "champion_mae": f"{report['champion']['metrics']['mae']:.4f}",
        "challenger_mae": f"{report['regression_metrics']['mae']['value']:.4f}", "champion_gate": "tie"}


def test_stronger_champion_rejects_the_challenger(job):
    report = E.main(argv(job), clients=(FakeSageMaker(packages((7, "Approved", 3))), FakeS3(job["files"])))
    gate = report["champion_gate"]
    assert gate["decision"] == "loss" and gate["passed"] is False and gate["improvement_mae"] < 0
    assert gate["message"].startswith("Champion gate failed (loss): challenger MAE")
    assert "vs champion v7 MAE" in gate["message"] and "worse" in gate["message"] and "Not registered" in gate["message"]


def test_weaker_champion_is_beaten(job):
    report = E.main(argv(job), clients=(FakeSageMaker(packages((3, "Approved", 1))), FakeS3(job["files"])))
    assert report["champion_gate"]["decision"] == "win" and report["champion_gate"]["passed"] is True


# ---- decisions at the boundary ------------------------------------------------------


def report_with(model_mae, champion_mae, version=2):
    return {"regression_metrics": {"mae": {"value": model_mae}},
            "champion": {"version": version, "metrics": {"mae": champion_mae}}}


@pytest.mark.parametrize("model_mae, champion_mae, minimum, decision, passed", [
    (4.6486, 4.6486, 0.0, "tie", True),          # retrain on the same data: passes
    (4.6485, 4.6486, 0.0, "win", True),
    (4.6487, 4.6486, 0.0, "loss", False),        # any loss fails at the default
    (4.75, 5.0, 0.05, "win", True),              # exactly 5% better, 5% required: passes (>=)
    (4.7501, 5.0, 0.05, "win", False),           # just under 5% better
    (5.05, 5.0, -0.01, "loss", True),            # tolerance: 1% worse allowed
    (5.0501, 5.0, -0.01, "loss", False),
    (4.6486, 4.6486, 0.01, "tie", False),        # a margin makes ties fail
])
def test_champion_gate_boundaries(model_mae, champion_mae, minimum, decision, passed):
    gate = E.champion_gate(report_with(model_mae, champion_mae), minimum)
    assert gate["decision"] == decision and gate["passed"] is passed and gate["applied"] is True
    assert gate["improvement_mae"] == pytest.approx(1 - model_mae / champion_mae)


def test_fail_messages_say_which_gate_and_by_how_much():
    champion = E.champion_gate(report_with(4.7758, 4.6486), 0.0)["message"]
    assert champion == ("Champion gate failed (loss): challenger MAE 4.7758 vs champion v2 MAE 4.6486: "
                        "2.74% worse; at least 0.00% improvement required, short by 2.74%. Not registered.")
    report = {"regression_metrics": {"mae": {"value": 4.9579}}, "baseline_metrics": {"mae": {"value": 5.1365}},
              "improvement": {"mae_vs_baseline": E.improvement(4.9579, 5.1365)}}  # the MaxDepth=1 demo
    baseline = E.gate_outcome(report, 0.05)["message"]
    assert baseline == ("Baseline gate failed: challenger MAE 4.9579 is 3.48% below the same-hour-last-week "
                        "baseline MAE 5.1365; at least 5.00% required, short by 1.52%. Not registered.")


def test_mlflow_records_the_champion_comparison(job):
    report = E.main(argv(job), clients=(FakeSageMaker(packages((7, "Approved", 3))), FakeS3(job["files"])))
    metrics = E.mlflow_metrics(report)
    assert metrics["champion_version"] == 7.0 and metrics["champion_gate_passed"] == 0.0
    assert metrics["champion_mae"] == report["champion"]["metrics"]["mae"]
    assert metrics["improvement_mae_vs_champion"] == report["champion_gate"]["improvement_mae"]
    args = E.parse_args(argv(job))
    assert E.mlflow_params(args)["gate_min_champion_improvement"] == 0.0


def test_no_group_means_no_lookup(job):
    """Local runs (and the older tests) pass no group: no AWS calls at all."""
    report = E.main(argv(job, group=""), clients=None)
    assert report["champion"]["version"] == 0 and report["champion_gate"]["applied"] is False


# ---- scripts --------------------------------------------------------------------------


def test_run_pipeline_param_overrides():
    known = {"MaxDepth", "NumRound", "MinChampionImprovement"}
    assert RP.parse_params(["MaxDepth=3", "MinChampionImprovement=0.01"], known) == {
        "MaxDepth": "3", "MinChampionImprovement": "0.01"}
    with pytest.raises(SystemExit, match="not a pipeline parameter"):
        RP.parse_params(["MaxDeth=3"], known)
    with pytest.raises(SystemExit, match="expected NAME=VALUE"):
        RP.parse_params(["MaxDepth"], known)


def test_send_traffic_window_end_is_padded():
    first = datetime(2026, 12, 5, 16, 13, 4, 700000, tzinfo=timezone.utc)
    last = datetime(2026, 12, 5, 16, 20, 5, 900000, tzinfo=timezone.utc)
    assert T.check_window_args(first, last) == "--start 2026-12-05T16:13:04Z --end 2026-12-05T16:21:05Z"
