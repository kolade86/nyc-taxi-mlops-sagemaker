"""Evaluate the trained model against the baseline (SageMaker processing step).

Runs in the same built-in XGBoost image that trained the model, so the model
file is read by the XGBoost version that wrote it.

Input:  --model-dir  model.tar.gz from the training job (contains xgboost-model)
        --test-dir   test.csv with header: pickup_hour, trips, features...
Output: --output-dir/evaluation.json, in the SageMaker model-metrics format
        (read by the quality gate and attached to the registered model)

Baseline: "same hour last week" (lag_168h). A model is only worth having if
it beats this simple rule.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import tarfile

import numpy as np
import pandas as pd

LABEL = "trips"
NON_FEATURE_COLUMNS = ("pickup_hour", LABEL)
BASELINE_COLUMN = "lag_168h"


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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    test = pd.read_csv(os.path.join(args.test_dir, "test.csv"))
    booster = load_booster(args.model_dir)
    y_true = test[LABEL].to_numpy()
    report = build_report(y_true, predict(booster, test), test[BASELINE_COLUMN].to_numpy())

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
