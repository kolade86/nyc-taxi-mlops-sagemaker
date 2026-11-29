"""Stage 6 helpers: traffic selection and payloads, month features, the shared
drift distance (src/monitoring/drift.py). No AWS."""

import json

import numpy as np
import pandas as pd
import pytest

import drift
import invoke_endpoint as V
import send_traffic as T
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


# ---- drift distance (src/monitoring/drift.py) ------------------------------------------


def reference_linf(a, b) -> float:
    """Independent numpy implementation (the original drift_analysis.py version)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.union1d(a, b)
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def test_linf_simple_cases():
    assert drift.linf(drift.Cdf.of([1, 2, 3]), drift.Cdf.of([1, 2, 3])) == 0.0
    assert drift.linf(drift.Cdf.of([0, 0, 0]), drift.Cdf.of([5, 5, 5])) == 1.0
    assert drift.linf(drift.Cdf.of([0, 0, 1, 1]), drift.Cdf.of([0, 1, 1, 1])) == pytest.approx(0.25)


@pytest.mark.parametrize("seed", range(5))
def test_linf_matches_an_independent_implementation(seed):
    rng = np.random.default_rng(seed)
    a = np.round(rng.gamma(1.5, 4, 3000), 1)     # ties, like trip counts and 1/168 means
    b = np.round(rng.gamma(2.0, 4, 700), 1)
    assert drift.linf(drift.Cdf.of(a), drift.Cdf.of(b)) == pytest.approx(reference_linf(a, b), abs=1e-12)


def test_cdf_round_trip_and_mean():
    cdf = drift.Cdf.of([3, 1, 1, 2.5])
    assert cdf.values == (1.0, 2.5, 3.0) and cdf.cumulative == (2, 3, 4) and cdf.n == 4
    assert drift.Cdf.from_json(json.loads(json.dumps(cdf.to_json()))) == cdf
    assert cdf.mean() == pytest.approx(7.5 / 4)


def test_robust_distance_subtracts_the_sampling_allowance():
    # 1.8 * sqrt((n + m) / (n m)) with n = 100_000, m = 1_000 is about 0.0573
    assert drift.robust(0.2, 100_000, 1_000) == pytest.approx(0.2 - 1.8 * np.sqrt(101_000 / 1e8))
    assert drift.robust(0.03, 100_000, 1_000) == 0.0
