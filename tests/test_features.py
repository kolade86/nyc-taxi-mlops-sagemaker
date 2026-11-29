"""features.py on tiny synthetic data: lags, the 24-hour rule, and the split."""

import numpy as np
import pandas as pd
import pytest

import features as F


def synthetic_months(zones=(1, 2), months=((2026, 8), (2026, 9)), seed=0):
    """Zone x hour grid in the Glue output shape (zone_id, pickup_hour, trips).

    Zone 1's count is its hour number since the start (0, 1, 2, ...), so any
    lag can be checked by arithmetic. Zone 2 gets random counts.
    """
    rng = np.random.default_rng(seed)
    out = {}
    start = F.month_hours(*months[0])[0]
    for ym in months:
        hours = F.month_hours(*ym)
        frames = []
        for z in zones:
            if z == 1:
                trips = ((hours - start) / pd.Timedelta(hours=1)).astype(int)
            else:
                trips = rng.poisson(3, len(hours))
            frames.append(pd.DataFrame({"zone_id": z, "pickup_hour": hours, "trips": trips}))
        out[ym] = pd.concat(frames, ignore_index=True)
    return out


def featurise(months):
    return F.drop_incomplete(F.add_features(F.complete_grid(months)))


def test_lags_are_exact():
    df = featurise(synthetic_months())
    z1 = df[df["PULocationID"] == 1]
    assert (z1["lag_24h"] == z1["trips"] - 24).all()
    assert (z1["lag_168h"] == z1["trips"] - 168).all()
    # mean of hours T-191 .. T-24 for a series equal to its hour number
    assert np.allclose(z1["rolling_mean_7d"], z1["trips"] - 24 - 83.5)


def test_calendar_features():
    df = featurise(synthetic_months())
    row = df[df["pickup_hour"] == pd.Timestamp("2026-08-15 13:00")].iloc[0]  # a Saturday
    assert (row["hour_of_day"], row["day_of_week"], row["is_weekend"]) == (13, 5, 1)


def test_first_week_dropped():
    df = featurise(synthetic_months())
    # rolling_mean_7d at T needs hours T-191..T-24, all inside August
    assert df["pickup_hour"].min() == pd.Timestamp("2026-08-01") + pd.Timedelta(hours=191)
    assert not df[F.FEATURES].isna().any().any()


@pytest.mark.parametrize("target", ["2026-08-20 10:00", "2026-09-01 00:00", "2026-09-17 18:00"])
def test_no_feature_uses_data_later_than_24h_before_target(target):
    """Scramble every count later than T-24 h; T's features must not change."""
    target = pd.Timestamp(target)
    months = synthetic_months()
    before = featurise(months)

    cutoff = target - pd.Timedelta(hours=F.HORIZON_HOURS)
    rng = np.random.default_rng(42)
    scrambled = {}
    for ym, df in months.items():
        df = df.copy()
        later = df["pickup_hour"] > cutoff
        df.loc[later, "trips"] = rng.integers(1000, 5000, later.sum())
        scrambled[ym] = df
    after = featurise(scrambled)

    pick = lambda d: d[d["pickup_hour"] == target].set_index("zone_id")[F.FEATURES]  # noqa: E731
    pd.testing.assert_frame_equal(pick(before), pick(after))


def test_scrambling_at_t_minus_24_does_change_features():
    """Control for the test above: T-24 itself is allowed and is used."""
    target = pd.Timestamp("2026-09-10 12:00")
    months = synthetic_months()
    before = featurise(months)
    df = months[(2026, 9)].copy()
    df.loc[df["pickup_hour"] == target - pd.Timedelta(hours=24), "trips"] += 100
    after = featurise({**months, (2026, 9): df})
    row = lambda d: d[(d["pickup_hour"] == target) & (d["PULocationID"] == 1)].iloc[0]  # noqa: E731
    assert row(after)["lag_24h"] == row(before)["lag_24h"] + 100


def test_split_happens_after_features():
    """The first test hour still has lags, taken from the end of the train month."""
    train, validation, test = F.split(featurise(synthetic_months()), (2026, 8), (2026, 9))
    first = test[(test["PULocationID"] == 1)].iloc[0]
    assert first["pickup_hour"] == pd.Timestamp("2026-09-01 00:00")
    assert first["lag_24h"] == first["trips"] - 24  # value from 2026-08-31 00:00
    assert len(test) == 2 * 30 * 24  # no test rows lost to the lag warm-up


def test_split_boundaries():
    train, validation, test = F.split(featurise(synthetic_months()), (2026, 8), (2026, 9))
    assert train["pickup_hour"].max() == pd.Timestamp("2026-08-24 23:00")
    assert validation["pickup_hour"].min() == pd.Timestamp("2026-08-25 00:00")
    assert validation["pickup_hour"].max() == pd.Timestamp("2026-08-31 23:00")
    assert test["pickup_hour"].dt.month.eq(9).all()


def test_zone_missing_from_a_month_is_zero_filled():
    months = synthetic_months(zones=(1, 2, 3))
    months[(2026, 9)] = months[(2026, 9)][lambda d: d["zone_id"] != 3]  # no trips in Sept
    grid = F.complete_grid(months)
    sept_z3 = grid[(grid["zone_id"] == 3) & (grid["pickup_hour"].dt.month == 9)]
    assert len(sept_z3) == 30 * 24 and (sept_z3["trips"] == 0).all()


def test_gap_between_months_gives_no_lags_instead_of_zeros():
    """Non-consecutive months: hours in the gap are unknown, not zero."""
    months = synthetic_months(months=((2026, 7), (2026, 9)))
    df = featurise(months)
    sept = df[df["pickup_hour"].dt.month == 9]
    # first Sept rows need August history, which was not loaded -> dropped
    assert sept["pickup_hour"].min() == pd.Timestamp("2026-09-01") + pd.Timedelta(hours=191)


def test_csv_formats(tmp_path):
    train, _, test = F.split(featurise(synthetic_months()), (2026, 8), (2026, 9))
    F.write_xgboost_csv(train, str(tmp_path / "train" / "train.csv"))
    F.write_with_header(test, str(tmp_path / "th" / "test.csv"))
    raw = pd.read_csv(tmp_path / "train" / "train.csv", header=None)
    assert raw.shape[1] == 1 + len(F.FEATURES)
    assert (raw[0] == train["trips"]).all()  # label first, no header
    head = pd.read_csv(tmp_path / "th" / "test.csv", nrows=1)
    assert list(head.columns) == ["pickup_hour", "trips"] + F.FEATURES
