"""Metric functions in src/pipeline/evaluate.py, including zero-heavy data."""

import math

import pytest

import evaluate as E


def test_mae_rmse_simple():
    y, p = [0, 2, 4], [1, 2, 1]
    assert E.mae(y, p) == pytest.approx(4 / 3)
    assert E.rmse(y, p) == pytest.approx(math.sqrt(10 / 3))


def test_wape_with_zero_actuals():
    # Two of four hours had no trips; MAPE would divide by zero, WAPE does not
    y, p = [0, 0, 5, 5], [1, 0, 4, 7]
    assert E.wape(y, p) == pytest.approx((1 + 0 + 1 + 2) / 10)


def test_wape_all_zero_is_undefined():
    assert E.wape([0, 0, 0], [1, 0, 2]) is None


def test_wape_perfect_forecast():
    assert E.wape([0, 3, 7], [0, 3, 7]) == 0.0


def test_improvement():
    assert E.improvement(9.0, 10.0) == pytest.approx(0.10)
    assert E.improvement(11.0, 10.0) == pytest.approx(-0.10)
    assert E.improvement(1.0, 0.0) == 0.0


def test_report_shape_for_gate_and_registry():
    report = E.build_report([0, 2, 4, 6], [0, 2, 4, 5], [1, 1, 5, 5])
    assert set(report["regression_metrics"]) == {"mae", "rmse", "wape"}
    assert report["regression_metrics"]["mae"]["value"] == pytest.approx(0.25)
    assert report["baseline_metrics"]["mae"]["value"] == pytest.approx(1.0)
    # the quality gate reads this path
    assert report["improvement"]["mae_vs_baseline"] == pytest.approx(0.75)
