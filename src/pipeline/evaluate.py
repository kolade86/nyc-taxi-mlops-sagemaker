"""Evaluate the trained model against the baseline (SageMaker processing step).

Runs in the same built-in XGBoost image that trained the model, so the model
file is read by the XGBoost version that wrote it.

Input:  --model-dir  model.tar.gz from the training job (contains xgboost-model)
        --test-dir   test.csv with header: pickup_hour, trips, features...
Output: --output-dir/evaluation.json, in the SageMaker model-metrics format
        (read by the quality gate and attached to the registered model)

Baseline: "same hour last week" (lag_168h). A model is only worth having if
it beats this simple rule.

Champion: the latest Approved version in the model package group, looked up
here at run time (so it works for any execution, however it was started).
Its model artifacts are scored on exactly the same test rows, in this same
XGBoost image, with the same metric functions. Two gates, both recorded
here and enforced by the pipeline's condition steps with the same numbers:

    baseline gate  (1 - model MAE / baseline MAE) >= --min-improvement
    champion gate  (1 - model MAE / champion MAE) >= --min-champion-improvement
                   (skipped, and recorded as such, when nothing is Approved)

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
    """Baseline gate: the model's MAE at least min_improvement below the baseline's."""
    improvement_mae = report["improvement"]["mae_vs_baseline"]
    passed = bool(improvement_mae >= min_improvement)
    model_mae = report["regression_metrics"]["mae"]["value"]
    baseline_mae = report["baseline_metrics"]["mae"]["value"]
    if passed:
        message = (f"Baseline gate passed: challenger MAE {model_mae:.4f} is {improvement_mae:.2%} below the "
                   f"same-hour-last-week baseline MAE {baseline_mae:.4f} (at least {min_improvement:.2%} required).")
    else:
        message = (f"Baseline gate failed: challenger MAE {model_mae:.4f} is {improvement_mae:.2%} below the "
                   f"same-hour-last-week baseline MAE {baseline_mae:.4f}; at least {min_improvement:.2%} required, "
                   f"short by {min_improvement - improvement_mae:.2%}. Not registered.")
    return {"min_improvement": min_improvement, "passed": passed, "message": message}


# ---------------------------------------------------------------------------
# Champion: the latest Approved version (looked up at run time)
# ---------------------------------------------------------------------------

NO_CHAMPION_VERSION = 0  # champion.version when nothing is Approved (the pipeline condition tests it)


def find_champion(sm, group: str) -> dict | None:
    """The latest (highest-numbered) Approved version in the group, or None.

    Approval is what deploys a version (EventBridge -> deploy Lambda), so in
    normal operation this is the version the endpoint serves, or is rolling
    out. Looked up in the Registry, not on the endpoint, so it also works
    when no endpoint exists (sandbox endpoints are deleted at session end).
    """
    approved = []
    for page in sm.get_paginator("list_model_packages").paginate(
            ModelPackageGroupName=group, ModelApprovalStatus="Approved"):
        approved += page["ModelPackageSummaryList"]
    if not approved:
        return None
    latest = max(approved, key=lambda p: int(p["ModelPackageVersion"]))
    package = sm.describe_model_package(ModelPackageName=latest["ModelPackageArn"])
    return {
        "version": int(package["ModelPackageVersion"]),
        "arn": package["ModelPackageArn"],
        "model_data": package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"],
        "git_sha": package.get("CustomerMetadataProperties", {}).get("git_sha"),
    }


def download_model(s3, uri: str, model_dir: str) -> None:
    """s3://bucket/key/model.tar.gz -> model_dir/model.tar.gz"""
    bucket, _, key = uri[len("s3://"):].partition("/")
    os.makedirs(model_dir, exist_ok=True)
    s3.download_file(bucket, key, os.path.join(model_dir, "model.tar.gz"))


def champion_section(champion: dict | None, champion_pred, y_true, group: str) -> dict:
    if champion is None:
        return {"version": NO_CHAMPION_VERSION, "status": f"none: no Approved version in {group}"}
    return {**champion, "status": "found", "metrics": all_metrics(y_true, champion_pred)}


def champion_gate(report: dict, min_champion_improvement: float) -> dict:
    """Champion gate: the challenger's MAE compared with the champion's.

    decision: win (lower MAE), tie (equal), loss (higher). It passes when
    improvement_mae = 1 - challenger MAE / champion MAE >= the minimum; with
    the default 0.0, wins and ties pass. Without a champion it does not
    apply: only the baseline gate decides, and the record says so.
    """
    champion = report["champion"]
    model_mae = report["regression_metrics"]["mae"]["value"]
    if champion["version"] == NO_CHAMPION_VERSION:
        return {
            "applied": False, "passed": True, "min_improvement": min_champion_improvement,
            # A number, so the pipeline condition can always read it; the
            # condition skips the comparison when champion.version is 0
            "improvement_mae": 0.0,
            "decision": "no champion: baseline gate only",
            "message": f"Champion gate not applied: {champion['status']}; the baseline gate alone decides.",
        }
    champion_mae = champion["metrics"]["mae"]
    # Rounded to 12 decimals: removes float noise (1 - 5.05/5.0 is
    # -0.010000000000000231) so a result exactly at the margin passes as the
    # rule says. The pipeline condition reads this same rounded value.
    improvement_mae = round(improvement(model_mae, champion_mae), 12)
    decision = "win" if model_mae < champion_mae else "tie" if model_mae == champion_mae else "loss"
    passed = bool(improvement_mae >= min_champion_improvement)
    versus = (f"challenger MAE {model_mae:.4f} vs champion v{champion['version']} MAE {champion_mae:.4f}: "
              + (f"{improvement_mae:.2%} better" if improvement_mae > 0 else
                 f"{-improvement_mae:.2%} worse" if improvement_mae < 0 else "equal"))
    if passed:
        message = f"Champion gate passed ({decision}): {versus} (at least {min_champion_improvement:.2%} required)."
    else:
        message = (f"Champion gate failed ({decision}): {versus}; at least {min_champion_improvement:.2%} "
                   f"improvement required, short by {min_champion_improvement - improvement_mae:.2%}. Not registered.")
    return {"applied": True, "passed": passed, "min_improvement": min_champion_improvement,
            "improvement_mae": improvement_mae, "decision": decision, "message": message}


def registry_metadata(report: dict) -> dict:
    """Strings for the registered package's CustomerMetadataProperties."""
    champion, gate = report["champion"], report["champion_gate"]
    return {
        "champion_version": str(champion["version"]) if gate["applied"] else "none",
        "champion_mae": f"{champion['metrics']['mae']:.4f}" if gate["applied"] else "none",
        "challenger_mae": f"{report['regression_metrics']['mae']['value']:.4f}",
        "champion_gate": gate["decision"],
    }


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
            "gate_min_champion_improvement": args.min_champion_improvement,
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
    champion, gate = report.get("champion"), report.get("champion_gate")
    if champion and gate:
        if gate["applied"]:
            for name, value in champion["metrics"].items():
                metrics[f"champion_{name}"] = value
            metrics["champion_version"] = champion["version"]
            metrics["improvement_mae_vs_champion"] = gate["improvement_mae"]
        metrics["champion_gate_min_improvement"] = gate["min_improvement"]
        metrics["champion_gate_passed"] = 1.0 if gate["passed"] else 0.0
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
        tags = {
            "quality_gate": "passed" if report["quality_gate"]["passed"] else "failed",
            "pipeline_execution_id": run_name,
            "git_sha": params.get("git_sha", ""),
        }
        if "champion_gate" in report:
            tags["champion_gate"] = report["champion_gate"]["decision"]
            tags["champion_version"] = str(report["champion"]["version"])
            tags["registered"] = "yes" if report["quality_gate"]["passed"] and report["champion_gate"]["passed"] else "no"
        mlflow.set_tags(tags)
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
    parser.add_argument("--min-champion-improvement", type=float, default=0.0)
    parser.add_argument("--model-package-group", default="",
                        help="group to find the champion in (latest Approved); empty = no champion lookup")
    parser.add_argument("--region", default=None, help="AWS region for the champion lookup")
    parser.add_argument("--mlflow-tracking-arn", default=NO_RUN, help='MLflow App ARN, or "none"')
    parser.add_argument("--experiment-name", default="local")
    parser.add_argument("--run-name", default="local")
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument("--train-month", default="")
    parser.add_argument("--test-month", default="")
    parser.add_argument("--hyperparameters", default="", help="key=value;key=value")
    return parser.parse_args(argv)


def aws_clients(region: str | None):
    import boto3  # in the XGBoost image; imported here so the metrics need no AWS

    session = boto3.Session(region_name=region)
    return session.client("sagemaker"), session.client("s3")


def main(argv=None, mlflow_module=None, clients=None) -> dict:
    args = parse_args(argv)

    test = pd.read_csv(os.path.join(args.test_dir, "test.csv"))
    booster = load_booster(args.model_dir)
    y_true = test[LABEL].to_numpy()
    report = build_report(y_true, predict(booster, test), test[BASELINE_COLUMN].to_numpy())
    report["quality_gate"] = gate_outcome(report, args.min_improvement)

    # Champion: found at run time; any error here fails the step rather than
    # silently skipping the gate. Only "nothing Approved" falls back.
    champion, champion_pred = None, None
    if args.model_package_group:
        sm, s3 = clients or aws_clients(args.region)
        champion = find_champion(sm, args.model_package_group)
        if champion:
            champion_dir = tempfile.mkdtemp(prefix="champion-")
            download_model(s3, champion["model_data"], champion_dir)
            champion_pred = predict(load_booster(champion_dir), test)  # the same test rows
    report["champion"] = champion_section(champion, champion_pred, y_true, args.model_package_group or "(no group)")
    report["champion_gate"] = champion_gate(report, args.min_champion_improvement)
    report["registry_metadata"] = registry_metadata(report)
    print(report["quality_gate"]["message"])
    print(report["champion_gate"]["message"])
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
