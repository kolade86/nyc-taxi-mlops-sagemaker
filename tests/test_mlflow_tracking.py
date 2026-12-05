"""MLflow tracking in src/pipeline/evaluate.py, with a fake mlflow module.

No network and no real MLflow: a MagicMock stands in for the mlflow module,
and a tiny XGBoost model is trained on the fly for the end-to-end tests.
"""

import json
import tarfile
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import evaluate as E

ARN = "arn:aws:sagemaker:us-east-1:000000000000:mlflow-app/app-TEST"


def fake_mlflow(run_id="run123"):
    mlflow = mock.MagicMock(name="mlflow")
    run = mock.MagicMock()
    run.info.run_id = run_id
    mlflow.start_run.return_value.__enter__.return_value = run
    mlflow.start_run.return_value.__exit__.return_value = False
    return mlflow


@pytest.fixture
def job_dirs(tmp_path):
    """model.tar.gz and test.csv laid out like the processing job's inputs."""
    import xgboost as xgb

    rng = np.random.default_rng(0)
    n = 200
    test = pd.DataFrame(
        {
            "pickup_hour": pd.date_range("2026-09-01", periods=n, freq="h"),
            "trips": rng.poisson(5, n),
            "hour_of_day": np.arange(n) % 24,
            "day_of_week": (np.arange(n) // 24) % 7,
            "is_weekend": 0,
            "PULocationID": 1,
            "lag_24h": rng.poisson(5, n),
            "lag_168h": rng.poisson(5, n),
            "rolling_mean_7d": 5.0,
        }
    )
    features = test.drop(columns=["pickup_hour", "trips"]).to_numpy(float)
    booster = xgb.train(
        {"objective": "count:poisson", "max_depth": 2},
        xgb.DMatrix(features, label=test["trips"]),
        num_boost_round=5,
    )
    model_dir, test_dir, out_dir = tmp_path / "model", tmp_path / "test", tmp_path / "out"
    model_dir.mkdir(), test_dir.mkdir()
    booster.save_model(str(tmp_path / "xgboost-model"))
    with tarfile.open(model_dir / "model.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "xgboost-model", arcname="xgboost-model")
    test.to_csv(test_dir / "test.csv", index=False)
    return model_dir, test_dir, out_dir


def argv(model_dir, test_dir, out_dir, tracking=ARN):
    return [
        "--model-dir", str(model_dir), "--test-dir", str(test_dir), "--output-dir", str(out_dir),
        "--min-improvement", "0.05",
        "--mlflow-tracking-arn", tracking,
        "--experiment-name", "nyc-taxi-mlops-dev-zone-demand",
        "--run-name", "exec42",
        "--git-sha", "abc123",
        "--train-month", "2026-08", "--test-month", "2026-09",
        "--hyperparameters", "objective=count:poisson;num_round=500;max_depth=6;eta=0.1",
    ]


# ---- the pieces ---------------------------------------------------------------


def test_parse_hyperparameters():
    assert E.parse_hyperparameters("objective=count:poisson;eta=0.1;") == {
        "objective": "count:poisson",
        "eta": "0.1",
    }


def test_gate_outcome():
    report = E.build_report([10, 10], [9.05, 9.05], [11, 9])  # model MAE 0.95, baseline MAE 1.0
    passed = E.gate_outcome(report, 0.05)
    assert passed["min_improvement"] == 0.05 and passed["passed"] is True
    assert passed["message"].startswith("Baseline gate passed")
    assert E.gate_outcome(report, 0.10)["passed"] is False


def test_metrics_skip_undefined_values():
    report = E.build_report([0, 2, 4], [0, 2, 3], [1, 1, 5])
    report["quality_gate"] = E.gate_outcome(report, 0.05)
    report["improvement"]["wape_vs_baseline"] = None
    metrics = E.mlflow_metrics(report)
    assert "improvement_wape" not in metrics
    assert metrics["gate_passed"] == 1.0
    assert {"model_mae", "model_rmse", "model_wape", "baseline_mae", "baseline_rmse", "baseline_wape"} <= set(metrics)


# ---- logging with a mocked MLflow ---------------------------------------------


def test_logs_one_run_with_params_metrics_gate_and_artifact(job_dirs):
    mlflow = fake_mlflow("run123")
    report = E.main(argv(*job_dirs), mlflow_module=mlflow)

    mlflow.set_tracking_uri.assert_called_once_with(ARN)
    mlflow.set_experiment.assert_called_once_with("nyc-taxi-mlops-dev-zone-demand")
    mlflow.start_run.assert_called_once_with(run_name="exec42")

    params = mlflow.log_params.call_args.args[0]
    assert params["num_round"] == "500" and params["eta"] == "0.1"
    assert params["train_month"] == "2026-08" and params["test_month"] == "2026-09"
    assert params["git_sha"] == "abc123" and params["gate_min_improvement"] == 0.05

    metrics = mlflow.log_metrics.call_args.args[0]
    for key in ("model_mae", "baseline_mae", "model_rmse", "baseline_wape", "improvement_mae", "gate_passed"):
        assert key in metrics
    tags = mlflow.set_tags.call_args.args[0]
    assert tags["quality_gate"] in ("passed", "failed")
    assert tags["pipeline_execution_id"] == "exec42"

    artifact = mlflow.log_artifact.call_args.args[0]
    assert artifact.endswith("evaluation.json")

    # the run ID reaches evaluation.json (read by the Register step)
    saved = json.loads((job_dirs[2] / "evaluation.json").read_text())
    assert saved["mlflow"]["run_id"] == "run123" and saved["mlflow"]["status"] == "logged"
    assert report["mlflow"]["run_id"] == "run123"


def test_artifact_already_contains_the_run_id(job_dirs):
    """evaluation.json is written with the run ID before it is logged."""
    mlflow = fake_mlflow("run777")
    seen = {}
    mlflow.log_artifact.side_effect = lambda path: seen.update(json.loads(open(path).read()))
    E.main(argv(*job_dirs), mlflow_module=mlflow)
    assert seen["mlflow"]["run_id"] == "run777"


# ---- MLflow problems never fail the evaluation ---------------------------------


def test_mlflow_unreachable_does_not_fail_evaluation(job_dirs, capsys):
    mlflow = fake_mlflow()
    mlflow.set_experiment.side_effect = ConnectionError("app unreachable")
    report = E.main(argv(*job_dirs), mlflow_module=mlflow)

    saved = json.loads((job_dirs[2] / "evaluation.json").read_text())
    assert saved["regression_metrics"]["mae"]["value"] >= 0  # evaluation completed
    assert "improvement" in saved and "quality_gate" in saved
    assert saved["mlflow"]["run_id"] == "none"
    assert saved["mlflow"]["status"].startswith("failed: ConnectionError")
    assert report["mlflow"]["run_id"] == "none"
    assert "WARNING: MLflow tracking skipped" in capsys.readouterr().out


def test_mlflow_install_failure_does_not_fail_evaluation(job_dirs):
    with mock.patch.object(E, "import_mlflow", side_effect=RuntimeError("pip: no network")):
        report = E.main(argv(*job_dirs))
    assert report["mlflow"]["run_id"] == "none"
    assert "RuntimeError" in report["mlflow"]["status"]
    assert (job_dirs[2] / "evaluation.json").exists()


def test_failure_after_run_started_keeps_the_run_id(job_dirs):
    mlflow = fake_mlflow("run555")
    mlflow.log_artifact.side_effect = PermissionError("s3 denied")
    report = E.main(argv(*job_dirs), mlflow_module=mlflow)
    assert report["mlflow"]["run_id"] == "run555"
    assert report["mlflow"]["status"].startswith("failed: PermissionError")


def test_tracking_disabled_without_arn(job_dirs):
    mlflow = fake_mlflow()
    report = E.main(argv(*job_dirs, tracking="none"), mlflow_module=mlflow)
    mlflow.set_tracking_uri.assert_not_called()
    assert report["mlflow"] == {"run_id": "none", "status": "disabled (no tracking ARN)"}
