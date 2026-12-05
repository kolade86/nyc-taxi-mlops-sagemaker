"""Feature engineering for 24-hour-ahead zone demand (SageMaker processing step).

Input:  processed/zone_hourly/year=YYYY/month=M/*.parquet
        columns zone_id, pickup_hour, trips (full zone x hour grid, zeros)
Output (all CSV):
    train/train.csv                  label first, no header (built-in XGBoost)
    validation/validation.csv        last 7 days of the train month, same format
    test/test.csv                    test month, same format
    test_with_header/test.csv        test month with a header row: pickup_hour,
                                     trips, then the features in model order;
                                     used by evaluate.py and as the baseline

The forecast is made 24 hours ahead. So every feature for target hour T may
only use trip counts from hour T-24 or earlier (calendar features are always
known in advance). The functions below are written so that rule is easy to
check, and tests/test_features.py checks it mechanically.

Runs in the SageMaker XGBoost container (pandas 1.x/2.x) and locally.
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

LABEL = "trips"

# Model input columns, in the order XGBoost sees them. evaluate.py reads the
# order from the header of test_with_header/test.csv, so this list is the one
# place it is defined.
FEATURES = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "PULocationID",
    "lag_24h",
    "lag_168h",
    "rolling_mean_7d",
]

HORIZON_HOURS = 24  # forecast made this many hours before the target hour
WEEK_HOURS = 168
VALIDATION_DAYS = 7


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def parse_month(value: str) -> tuple[int, int]:
    """'2026-08' -> (2026, 8)"""
    year, month = value.split("-")
    return int(year), int(month)


def parse_months(value: str) -> list[tuple[int, int]]:
    """'2026-07,2026-08' -> [(2026, 7), (2026, 8)] (the train window; one month is the usual case)"""
    return [parse_month(v.strip()) for v in value.split(",") if v.strip()]


def month_hours(year: int, month: int) -> pd.DatetimeIndex:
    """Every hour of the month, e.g. 744 timestamps for August."""
    start = pd.Timestamp(year=year, month=month, day=1)
    return pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")


def load_month(input_dir: str, year: int, month: int) -> pd.DataFrame:
    """Read one month of the Glue output (partition folders month=8, not 08)."""
    pattern = os.path.join(input_dir, f"year={year}", f"month={month}", "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No Parquet files match {pattern}")
    df = pd.concat((pd.read_parquet(f, columns=["zone_id", "pickup_hour", LABEL]) for f in files))
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])
    return df


def complete_grid(months: dict[tuple[int, int], pd.DataFrame]) -> pd.DataFrame:
    """Every zone seen in any loaded month x every hour of each month.

    The Glue grid is per month: a zone with no trips at all in one month is
    absent from that month. Its true count there is 0, so it is filled with 0
    here, which keeps every zone's hourly series unbroken across the months.
    """
    zones = sorted(set().union(*(set(df["zone_id"]) for df in months.values())))
    parts = []
    for (year, month), df in months.items():
        grid = pd.MultiIndex.from_product(
            [zones, month_hours(year, month)], names=["zone_id", "pickup_hour"]
        )
        counts = df.set_index(["zone_id", "pickup_hour"])[LABEL]
        parts.append(counts.reindex(grid, fill_value=0).reset_index())
    out = pd.concat(parts, ignore_index=True)
    out[LABEL] = out[LABEL].astype("int64")
    return out.sort_values(["zone_id", "pickup_hour"], ignore_index=True)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the model features to a zone x hour table of trip counts.

    Each zone's series is first laid on a regular hourly clock (any hour not
    loaded, e.g. between two non-consecutive months, becomes NaN rather than
    0). On a regular clock "shift(24)" means exactly "24 hours earlier", and
    a lag that falls on a missing hour comes out NaN and is dropped later.
    """
    df = df.sort_values(["zone_id", "pickup_hour"])
    clock = pd.date_range(df["pickup_hour"].min(), df["pickup_hour"].max(), freq="h")
    index = pd.MultiIndex.from_product([df["zone_id"].unique(), clock], names=["zone_id", "pickup_hour"])
    trips = df.set_index(["zone_id", "pickup_hour"])[LABEL].reindex(index).astype("float64")
    by_zone = trips.groupby(level="zone_id")

    out = trips.rename(LABEL).to_frame()

    # Trips in the same zone 24 hours before the target: the most recent
    # count we are allowed to know.
    out["lag_24h"] = by_zone.shift(HORIZON_HOURS)

    # Trips in the same zone and hour one week before: captures the weekly
    # rhythm (Monday 8am looks like last Monday 8am). Also the baseline.
    out["lag_168h"] = by_zone.shift(WEEK_HOURS)

    # Average hourly trips over the 7 days (168 hours) ending 24 hours before
    # the target: the zone's recent general level. rolling(168) at hour h
    # averages h-167..h; shifting that by 24 makes it end at T-24.
    # min_periods=168: no partial windows, so the first week has no value.
    rolling = by_zone.transform(lambda s: s.rolling(WEEK_HOURS, min_periods=WEEK_HOURS).mean())
    out["rolling_mean_7d"] = rolling.groupby(level="zone_id").shift(HORIZON_HOURS)

    out = out.reset_index()
    # Hours that were only on the clock to keep the spacing regular
    out = out[out[LABEL].notna()]

    # Calendar features: known for any future hour, so always allowed.
    out["hour_of_day"] = out["pickup_hour"].dt.hour
    out["day_of_week"] = out["pickup_hour"].dt.day_of_week  # Monday = 0
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int64")
    # The zone ID as a number. Trees can split on it to learn per-zone levels.
    out["PULocationID"] = out["zone_id"].astype("int64")

    out[LABEL] = out[LABEL].astype("int64")
    return out.reset_index(drop=True)


def drop_incomplete(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose lag features are unavailable (the first ~8 days of the
    earliest month: lag_168h needs 7 days of history, rolling_mean_7d 8)."""
    return df.dropna(subset=["lag_24h", "lag_168h", "rolling_mean_7d"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Split (after the features are computed)
# ---------------------------------------------------------------------------


def split(df: pd.DataFrame, train_months, test_month: tuple[int, int]):
    """Split by calendar month, then carve validation off the end of train.

    train_months: one (year, month) or a list of them (the train window).
    Done AFTER add_features, so the first test hours get their lags from the
    end of the train window, exactly as they would in production.
    """
    if isinstance(train_months, tuple):
        train_months = [train_months]
    hours = df["pickup_hour"]
    in_train = pd.Series(False, index=df.index)
    for year, month in train_months:
        in_train |= (hours.dt.year == year) & (hours.dt.month == month)
    in_test = (hours.dt.year == test_month[0]) & (hours.dt.month == test_month[1])

    train_end = month_hours(*max(train_months))[-1] + pd.Timedelta(hours=1)
    validation_start = train_end - pd.Timedelta(days=VALIDATION_DAYS)
    in_validation = in_train & (hours >= validation_start)

    return (
        df[in_train & ~in_validation].reset_index(drop=True),
        df[in_validation].reset_index(drop=True),
        df[in_test].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_xgboost_csv(df: pd.DataFrame, path: str) -> None:
    """Built-in XGBoost CSV: label in the first column, no header, no index."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df[[LABEL] + FEATURES].to_csv(path, header=False, index=False)


def write_with_header(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df[["pickup_hour", LABEL] + FEATURES].to_csv(path, header=True, index=False)


def build(input_dir: str, train_month: str, test_month: str):
    """Load, complete, featurise, drop incomplete rows, split.

    train_month: "YYYY-MM", or a comma-separated train window
    ("2026-07,2026-08"; config/data.yaml training.train_months)."""
    train_yms, test_ym = parse_months(train_month), parse_month(test_month)
    if not train_yms:
        raise ValueError("no train month")
    if test_ym in train_yms:
        raise ValueError("train and test month must differ")
    if max(train_yms) >= test_ym:
        raise ValueError("train months must come before the test month")
    months = {ym: load_month(input_dir, *ym) for ym in sorted(set(train_yms) | {test_ym})}
    features = drop_incomplete(add_features(complete_grid(months)))
    return split(features, train_yms, test_ym)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-month", required=True, help="YYYY-MM, or a comma-separated train window")
    parser.add_argument("--test-month", required=True, help="YYYY-MM")
    args = parser.parse_args(argv)

    train, validation, test = build(args.input_dir, args.train_month, args.test_month)
    out = args.output_dir
    write_xgboost_csv(train, os.path.join(out, "train", "train.csv"))
    write_xgboost_csv(validation, os.path.join(out, "validation", "validation.csv"))
    write_xgboost_csv(test, os.path.join(out, "test", "test.csv"))
    write_with_header(test, os.path.join(out, "test_with_header", "test.csv"))

    for name, part in (("train", train), ("validation", validation), ("test", test)):
        print(
            f"{name:<10} rows {len(part):>7,}  zones {part['PULocationID'].nunique():>3}  "
            f"{part['pickup_hour'].min()} .. {part['pickup_hour'].max()}  "
            f"zero share {(part[LABEL] == 0).mean():.1%}"
        )


if __name__ == "__main__":
    main()
