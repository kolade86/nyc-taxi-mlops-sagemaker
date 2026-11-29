#!/usr/bin/env python3
"""Measure feature drift the way Model Monitor's data-quality check does.

    python scripts/drift_analysis.py                          # processed data from S3
    python scripts/drift_analysis.py --processed-dir DIR      # local copy of processed/zone_hourly

Compares the August training features (the model's training + validation
rows) with September (test month) and January (held-out drift month).

The distance is the one Model Monitor's analyzer (Deequ) uses for numerical
features: the largest gap between the two cumulative distributions
(L-infinity, i.e. the Kolmogorov-Smirnov statistic). "Robust" subtracts a
sampling allowance, 1.8 * sqrt((n + m) / (n * m)), so small samples don't
trigger false alarms; the default violation threshold is 0.1. Model Monitor
builds the distributions from KLL sketches, so its numbers can differ
slightly from these exact ones.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from month_features import F, ProcessedData, month_features, training_features

THRESHOLD = 0.1
C_ALPHA = 1.8  # Deequ's default


def linf(a, b) -> float:
    """Max |CDF_a(x) - CDF_b(x)| over all values x."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.union1d(a, b)
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def robust(distance: float, n: int, m: int) -> float:
    return max(0.0, distance - C_ALPHA * np.sqrt((n + m) / (n * m)))


def compare(baseline: pd.DataFrame, current: pd.DataFrame, sample_sizes=(1000, 2000)) -> pd.DataFrame:
    rows = []
    for i, feature in enumerate(F.FEATURES):
        d = linf(baseline[feature], current[feature])
        row = {"column": f"_c{i}", "feature": feature, "linf": d, "robust_all": robust(d, len(baseline), len(current))}
        for m in sample_sizes:
            row[f"robust_m{m}"] = robust(d, len(baseline), m)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", help="local processed/zone_hourly directory (default: S3)")
    parser.add_argument("--bucket", help="data bucket (default: terraform output data_bucket_name)")
    parser.add_argument("--train-month", default="2026-08")
    parser.add_argument("--test-month", default="2026-09", help="the pipeline's test month (shapes the training grid)")
    parser.add_argument("--compare", nargs="+", default=["2026-09", "2026-01"])
    args = parser.parse_args(argv)

    if args.processed_dir:
        source = ProcessedData(local_dir=args.processed_dir)
    else:
        from tf_output import terraform_output

        source = ProcessedData(bucket=args.bucket or terraform_output("data_bucket_name"))

    baseline = training_features(args.train_month, args.test_month, source)
    print(f"Baseline {args.train_month}: {len(baseline):,} rows (the pipeline's training + validation rows)")
    for month in args.compare:
        current = month_features(month, source)
        table = compare(baseline, current)
        flagged = table[table["robust_all"] >= THRESHOLD]["feature"].tolist()
        print(f"\n{args.train_month} vs {month} ({len(current):,} rows): "
              + (f"DRIFT on {', '.join(flagged)}" if flagged else f"no feature at or above {THRESHOLD}"))
        print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
