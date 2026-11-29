"""Stage 6 helpers: traffic selection and payloads, month features, the
violations report, baseline settings, cleanup names, drift distance. No AWS."""

import json

import numpy as np
import pandas as pd
import pytest

import delete_endpoint as D
import drift_analysis as DA
import invoke_endpoint as V
import monitoring_report as R
import send_traffic as T
import setup_monitoring as S
from month_features import F, ProcessedData, month_features

EP = "nyc-taxi-mlops-dev-zone-demand"


# ---- synthetic processed data (Glue output layout) ----------------------------------


def write_month(root, year, month, zones=(1, 161), seed=0):
    rng = np.random.default_rng(seed + month)
    hours = F.month_hours(year, month)
    df = pd.concat(
        pd.DataFrame({"zone_id": z, "pickup_hour": hours, "trips": rng.poisson(3 if z == 1 else 40, len(hours))})
        for z in zones
    )
    path = root / f"year={year}" / f"month={month}"
    path.mkdir(parents=True)
    df.to_parquet(path / "part-00000.parquet", index=False)


@pytest.fixture
def processed(tmp_path):
    for year, month in ((2026, 8), (2026, 9), (2026, 1)):
        write_month(tmp_path, year, month)
    return ProcessedData(local_dir=str(tmp_path))


def test_september_takes_its_lags_from_august(processed):
    sep = month_features("2026-09", processed)
    assert sep["pickup_hour"].min() == pd.Timestamp("2026-09-01 00:00")  # no warm-up lost
    assert len(sep) == 2 * 30 * 24
    assert not sep[F.FEATURES].isna().any().any()


def test_january_stands_alone_and_drops_its_warm_up(processed):
    jan = month_features("2026-01", processed)  # December was never processed
    assert jan["pickup_hour"].min() == pd.Timestamp("2026-01-01") + pd.Timedelta(hours=191)
    assert jan["pickup_hour"].dt.month.eq(1).all()


# ---- send_traffic: row selection and payload ------------------------------------------


@pytest.fixture
def rows(processed):
    return month_features("2026-09", processed)


def test_random_selection_is_seeded_and_spread_over_the_month(rows):
    a, b = T.select_rows(rows, 200, seed=7), T.select_rows(rows, 200, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 200
    assert a["PULocationID"].nunique() == 2 and a["pickup_hour"].dt.day.nunique() > 20
    assert not T.select_rows(rows, 200, seed=8).equals(a)


def test_zone_and_start_select_consecutive_hours(rows):
    picked = T.select_rows(rows, 4, zone=161, start="2026-09-15 07:00")
    assert picked["PULocationID"].eq(161).all()
    assert list(picked["pickup_hour"]) == list(pd.date_range("2026-09-15 07:00", periods=4, freq="h"))


def test_fewer_rows_than_requested_returns_all(rows):
    assert len(T.select_rows(rows, 10_000, zone=1)) == 30 * 24


def test_payload_matches_the_training_csv_format(rows):
    picked = T.select_rows(rows, 3, seed=1)
    lines = T.payload_lines(picked)
    assert len(lines) == 3
    training_style = picked[F.FEATURES].to_csv(header=False, index=False, lineterminator="\n").splitlines()
    assert lines == training_style  # same text the baseline was built from
    for line in lines:
        values = line.split(",")
        assert len(values) == len(F.FEATURES)  # 7 features, no label, no header
        assert "." not in values[0] and "." in values[4]  # ints stay ints, lags stay 5.0-style floats


def test_invoke_endpoint_zone_and_start(rows):
    test = rows.assign(pickup_hour=rows["pickup_hour"].astype(str))  # as read from CSV
    picked = V.choose_rows(test, 3, zone=161, start="2026-09-15 07:00")
    assert list(picked["pickup_hour"]) == ["2026-09-15 07:00:00", "2026-09-15 08:00:00", "2026-09-15 09:00:00"]


# ---- monitoring_report: violations in plain language ------------------------------------

VIOLATIONS = {
    "violations": [
        {"feature_name": "_c6", "constraint_check_type": "baseline_drift_check",
         "description": "Baseline drift distance: 0.2197 exceeds threshold: 0.1"},
        {"feature_name": "_c4", "constraint_check_type": "baseline_drift_check",
         "description": "Baseline drift distance: 0.1023 exceeds threshold: 0.1"},
        {"feature_name": "_c3", "constraint_check_type": "data_type_check",
         "description": "Data type match requirement is not met. Expected data type: Integral, Expected match: 100.0%. Observed: Only 98.5% of data is Integral."},
    ]
}
CURRENT = {"features": [{"name": "_c6", "numerical_statistics": {"mean": 23.4}},
                        {"name": "_c4", "numerical_statistics": {"mean": 22.9}}]}
BASELINE = {"features": [{"name": "_c6", "numerical_statistics": {"mean": 18.1}},
                         {"name": "_c4", "numerical_statistics": {"mean": 17.6}}]}


def test_report_explains_violations():
    lines = R.explain_all(VIOLATIONS, CURRENT, BASELINE)
    assert lines[0] == ("rolling_mean_7d (_c6): distribution drifted from the training data "
                        "(distance 0.220, threshold 0.1); mean 23.40 now vs 18.10 in training")
    assert lines[1].startswith("lag_24h (_c4): distribution drifted")
    assert lines[2].startswith("PULocationID (_c3): values of an unexpected type")
    assert "Only 98.5% of data is Integral" in lines[2]


def test_report_without_statistics_or_violations():
    assert R.explain_all({}) == []
    assert R.explain(VIOLATIONS["violations"][0]) == (
        "rolling_mean_7d (_c6): distribution drifted from the training data (distance 0.220, threshold 0.1)")
    assert R.feature_name("_c9") == "_c9" and R.feature_name("other") == "other"


# ---- setup_monitoring: baseline input and drift settings ---------------------------------


def test_baseline_input_drops_the_label_and_keeps_the_format():
    train = b"7,8,1,0,161,5.0,6.0,5.5\n0,9,1,0,1,0.0,0.0,0.1\n"
    validation = b"3,10,1,0,161,4.0,2.0,5.2\n"
    assert S.baseline_input_csv(train, validation) == (
        "8,1,0,161,5.0,6.0,5.5\n9,1,0,1,0.0,0.0,0.1\n10,1,0,161,4.0,2.0,5.2\n")


def test_pin_drift_check_sets_defaults_explicitly_and_is_idempotent():
    generated = {"monitoring_config": {"emit_metrics": "Enabled",
                                       "distribution_constraints": {"perform_comparison": "Enabled", "comparison_threshold": 0.1}}}
    pinned, changes = S.pin_drift_check(json.loads(json.dumps(generated)))
    assert pinned["monitoring_config"]["distribution_constraints"] == {
        "perform_comparison": "Enabled", "comparison_threshold": 0.1, "comparison_method": "Robust"}
    assert changes == ["comparison_method: None -> 'Robust'"]
    assert S.pin_drift_check(pinned)[1] == []


def test_schedule_names_match_terraform_alarm():
    n = S.names(EP)
    assert n["hourly_schedule"] == f"{EP}-data-quality"   # terraform: modules/monitoring schedule_names
    assert n["now_schedule"] == f"{EP}-data-quality-now"


# ---- delete_endpoint: only this project's monitoring resources ----------------------------


def test_cleanup_matches_only_our_monitoring_names():
    schedules, job_defs = D.monitoring_names(EP)
    assert schedules.match(f"{EP}-data-quality") and schedules.match(f"{EP}-data-quality-now")
    assert job_defs.match(f"{EP}-dq") and job_defs.match(f"{EP}-dq-now-20261129-120000")
    for other in (f"{EP}-data-quality-x", "someone-data-quality", f"{EP}-dq-other", f"x{EP}-dq"):
        assert not schedules.match(other) and not job_defs.match(other), other


# ---- drift distance ------------------------------------------------------------------------


def test_linf_distance():
    assert DA.linf([1, 2, 3], [1, 2, 3]) == 0.0
    assert DA.linf([0, 0, 0], [5, 5, 5]) == 1.0
    assert DA.linf([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.25)


def test_robust_distance_subtracts_the_sampling_allowance():
    # 1.8 * sqrt((n + m) / (n m)) with n = 100_000, m = 1_000 is about 0.0573
    assert DA.robust(0.2, 100_000, 1_000) == pytest.approx(0.2 - 1.8 * np.sqrt(101_000 / 1e8))
    assert DA.robust(0.03, 100_000, 1_000) == 0.0
