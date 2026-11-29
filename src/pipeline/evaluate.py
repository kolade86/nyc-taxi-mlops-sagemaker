"""Evaluate the trained model against the baseline (SageMaker processing step).

Runs in the same built-in XGBoost image that trained the model, so the model
file is read by the XGBoost version that wrote it.

Input:  --model-dir  model.tar.gz from the training job (contains xgboost-model)
        --test-dir   test.csv with header: pickup_hour, trips, features...
Output: --output-dir/evaluation.json, in the SageMaker model-metrics format
        (read by the quality gate and attached to the registered model)

Baseline: "same hour last week" (lag_168h). A model is only worth having if
it beats this simple rule.

MLflow: when --mlflow-tracking-arn is an MLflow App ARN, one run is logged
per pipeline execution (run name = execution ID) with the hyperparameters,
months, git SHA, all metrics, the gate threshold and outcome, and
evaluation.json as an artifact. Tracking is best effort: if MLflow cannot be
installed or reached, a warning is printed and the evaluation carries on.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pandas as pd

LABEL = "trips"
NON_FEATURE_COLUMNS = ("pickup_hour", LABEL)
BASELINE_COLUMN = "lag_168h"

# MLflow client installed inside the job: mlflow-skinny (tracking client, no
# server or UI) at the MLflow App's server version, plus the SageMaker plugin
# that signs requests to the app's ARN.
MLFLOW_PACKAGES = ("mlflow-skinny==3.16.0", "sagemaker-mlflow==0.6.0")
# Pinned to their installed versions during that install, so pip can never
# change the libraries the evaluation itself uses.
PROTECTED_PACKAGES = ("numpy", "pandas", "xgboost", "scipy", "scikit-learn")
NO_RUN = "none"


# ---------------------------------------------------------------------------
# Metrics (pure functions, unit-tested)
# ---------------------------------------------------------------------------


def mae(y_true, y_pred) -> float:
    """Mean absolute error: on average, how many trips the forecast is off by."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: like MAE but punishes big misses more."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true, y_pred) -> float | None:
    """Weighted absolute percentage error: total absolute error / total trips.

    Unlike MAPE it does not divide row by row, so zero-trip hours (a third to
    a half of this data) are fine. Undefined only if there are no trips at
    all, in which case None is returned.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    total = np.sum(np.abs(y_true))
    if total == 0:
        return None
    return float(np.sum(np.abs(y_true - y_pred)) / total)


def all_metrics(y_true, y_pred) -> dict:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred), "wape": wape(y_true, y_pred)}


def improvement(model_value: float, baseline_value: float) -> float:
    """Relative reduction vs the baseline: 0.12 means 12% lower than baseline."""
    if baseline_value == 0:
        return 0.0
    return 1.0 - model_value / baseline_value


def build_report(y_true, model_pred, baseline_pred) -> dict:
    """evaluation.json content.

    regression_metrics follows the SageMaker model quality format
    ({"metric": {"value": ...}}), so Studio shows it on the model package.
    baseline_metrics and improvement are extra keys used by the quality gate
    and for reviewers.
    """
    model = all_metrics(y_true, model_pred)
    baseline = all_metrics(y_true, baseline_pred)
    return {
        "regression_metrics": {k: {"value": v} for k, v in model.items()},
        "baseline_metrics": {k: {"value": v} for k, v in baseline.items()},
        "baseline": "same hour last week (lag_168h)",
        "improvement": {
            "mae_vs_baseline": improvement(model["mae"], baseline["mae"]),
            "wape_vs_baseline": (
                improvement(model["wape"], baseline["wape"])
                if model["wape"] is not None and baseline["wape"]
                else None
            ),
        },
        "rows": int(len(np.asarray(y_true))),
    }


# ---------------------------------------------------------------------------
# Model loading and prediction
# ---------------------------------------------------------------------------


def load_booster(model_dir: str):
    """Unpack model.tar.gz and load the booster written by built-in XGBoost."""
    import xgboost as xgb

    tarball = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tarball):
        with tarfile.open(tarball) as tar:
            if hasattr(tarfile, "data_filter"):  # refuse odd paths/links where supported
                tar.extractall(model_dir, filter="data")
            else:
                tar.extractall(model_dir)
    path = os.path.join(model_dir, "xgboost-model")
    booster = xgb.Booster()
    try:
        booster.load_model(path)  # XGBoost's own format (built-in 1.3-1 and later)
    except xgb.core.XGBoostError:
        with open(path, "rb") as f:  # older containers pickled the booster
            booster = pickle.load(f)
    return booster


def feature_columns(test: pd.DataFrame) -> list[str]:
    """Features in file order, which is the order the model was trained on."""
    return [c for c in test.columns if c not in NON_FEATURE_COLUMNS]


def predict(booster, test: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    # No feature names: the model was trained on headerless CSV (f0, f1, ...)
    matrix = xgb.DMatrix(test[feature_columns(test)].to_numpy(dtype=float))
    return booster.predict(matrix)


# ---------------------------------------------------------------------------
# Quality gate outcome (the pipeline's Condition step decides; this records
# the same comparison so MLflow shows it)
# ---------------------------------------------------------------------------


def gate_outcome(report: dict, min_improvement: float) -> dict:
    improvement_mae = report["improvement"]["mae_vs_baseline"]
    return {"min_improvement": min_improvement, "passed": bool(improvement_mae >= min_improvement)}


# ---------------------------------------------------------------------------
# MLflow tracking (best effort)
# ---------------------------------------------------------------------------


def parse_hyperparameters(value: str) -> dict:
    """'objective=count:poisson;max_depth=6' -> {'objective': 'count:poisson', 'max_depth': '6'}"""
    pairs = (item.split("=", 1) for item in value.split(";") if "=" in item)
    return {key.strip(): val.strip() for key, val in pairs}


def mlflow_params(args) -> dict:
    """What the run was configured with: hyperparameters, data, code version."""
    params = parse_hyperparameters(args.hyperparameters)
    params.update(
        {
            "train_month": args.train_month,
            "test_month": args.test_month,
            "git_sha": args.git_sha,
            "gate_min_improvement": args.min_improvement,
        }
    )
    return params


def mlflow_metrics(report: dict) -> dict:
    """Every number worth comparing across runs. Undefined values (None) are
    skipped: MLflow metrics must be numbers."""
    metrics = {}
    for prefix, section in (("model", "regression_metrics"), ("baseline", "baseline_metrics")):
        for name, entry in report[section].items():
            metrics[f"{prefix}_{name}"] = entry["value"]
    metrics["improvement_mae"] = report["improvement"]["mae_vs_baseline"]
    metrics["improvement_wape"] = report["improvement"]["wape_vs_baseline"]
    metrics["gate_min_improvement"] = report["quality_gate"]["min_improvement"]
    metrics["gate_passed"] = 1.0 if report["quality_gate"]["passed"] else 0.0
    return {k: float(v) for k, v in metrics.items() if v is not None}


def log_run(mlflow, *, tracking_uri, experiment, run_name, params, report, write_report) -> str:
    """Log one run and return its ID.

    report["mlflow"] is filled in as soon as the run exists, so the run ID is
    known (and ends up in evaluation.json) even if a later call fails.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        report["mlflow"] = {
            "run_id": run_id,
            "tracking_arn": tracking_uri,
            "experiment": experiment,
            "run_name": run_name,
            "status": "logged",
        }
        path = write_report(report)  # evaluation.json, now including the run ID
        mlflow.log_params(params)
        mlflow.log_metrics(mlflow_metrics(report))
        mlflow.set_tags(
            {
                "quality_gate": "passed" if report["quality_gate"]["passed"] else "failed",
                "pipeline_execution_id": run_name,
                "git_sha": params.get("git_sha", ""),
            }
        )
        mlflow.log_artifact(path)
    return run_id


def import_mlflow():
    """Import mlflow, installing the pinned client into the job if needed.

    The job container is throwaway and runs only this script, so installing
    into it is fine. pip may upgrade small shared libraries (requests,
    urllib3, protobuf); the libraries the evaluation uses are pinned.
    """
    try:
        import mlflow  # noqa: F401
        import sagemaker_mlflow  # noqa: F401
    except ImportError:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as constraints:
            for package in PROTECTED_PACKAGES:
                try:
                    constraints.write(f"{package}=={importlib.metadata.version(package)}\n")
                except importlib.metadata.PackageNotFoundError:
                    pass
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input",
             "--disable-pip-version-check", "--timeout", "60",
             "-c", constraints.name, *MLFLOW_PACKAGES],
            check=True,
            timeout=600,
        )
    import mlflow

    return mlflow


def track(report: dict, args, write_report, mlflow_module=None) -> None:
    """Log the run to MLflow; never raise. Records the outcome in report["mlflow"]."""
    if not args.mlflow_tracking_arn or args.mlflow_tracking_arn == NO_RUN:
        report["mlflow"] = {"run_id": NO_RUN, "status": "disabled (no tracking ARN)"}
        return
    # Fail fast instead of retrying for minutes when the app is unreachable
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")
    try:
        mlflow = mlflow_module or import_mlflow()
        run_id = log_run(
            mlflow,
            tracking_uri=args.mlflow_tracking_arn,
            experiment=args.experiment_name,
            run_name=args.run_name,
            params=mlflow_params(args),
            report=report,
            write_report=write_report,
        )
        print(f"MLflow: logged run {run_id} in experiment {args.experiment_name}")
    except Exception as exc:  # tracking must never fail the pipeline
        previous = report.get("mlflow", {})
        report["mlflow"] = {
            "run_id": previous.get("run_id", NO_RUN),
            "tracking_arn": args.mlflow_tracking_arn,
            "status": f"failed: {type(exc).__name__}: {exc}"[:500],
        }
        print(f"WARNING: MLflow tracking skipped, evaluation continues: {type(exc).__name__}: {exc}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-improvement", type=float, default=0.05)
    parser.add_argument("--mlflow-tracking-arn", default=NO_RUN, help='MLflow App ARN, or "none"')
    parser.add_argument("--experiment-name", default="local")
    parser.add_argument("--run-name", default="local")
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument("--train-month", default="")
    parser.add_argument("--test-month", default="")
    parser.add_argument("--hyperparameters", default="", help="key=value;key=value")
    return parser.parse_args(argv)


def main(argv=None, mlflow_module=None) -> dict:
    args = parse_args(argv)

    test = pd.read_csv(os.path.join(args.test_dir, "test.csv"))
    booster = load_booster(args.model_dir)
    y_true = test[LABEL].to_numpy()
    report = build_report(y_true, predict(booster, test), test[BASELINE_COLUMN].to_numpy())
    report["quality_gate"] = gate_outcome(report, args.min_improvement)
    report["run"] = {"pipeline_execution_id": args.run_name, "git_sha": args.git_sha}

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "evaluation.json")

    def write_report(r: dict) -> str:
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        return path

    write_report(report)  # written before tracking, so it exists whatever happens
    track(report, args, write_report, mlflow_module)
    write_report(report)  # final version, with the MLflow outcome
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
