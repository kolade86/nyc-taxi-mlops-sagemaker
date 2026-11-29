#!/usr/bin/env python3
"""Measure feature drift between the training month and other months.

    python scripts/drift_analysis.py                          # processed data from S3
    python scripts/drift_analysis.py --processed-dir DIR      # local copy of processed/zone_hourly

Compares the August training features (the model's training + validation
rows) with September (test month) and January (held-out drift month), using
the drift distance in src/monitoring/drift.py: the same code the drift Lambda
runs, and the same distance Model Monitor's data-quality check used (L-inf /
Kolmogorov-Smirnov, minus a sampling allowance, violation at >= 0.1).

robust_all treats the whole month as the sample; robust_m1000/m2000 show
what a drift check would report on 1,000 or 2,000 captured requests from
that month (a smaller sample gets a bigger allowance).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "monitoring"))

import drift  # noqa: E402
from month_features import F, ProcessedData, month_features, training_features  # noqa: E402

THRESHOLD = drift.THRESHOLD


def compare(baseline: pd.DataFrame, current: pd.DataFrame, sample_sizes=(1000, 2000)) -> pd.DataFrame:
    base = {f: drift.Cdf.of(baseline[f]) for f in F.FEATURES}
    rows = []
    for r in drift.compare(base, {f: current[f].tolist() for f in F.FEATURES}, F.FEATURES):
        row = {"column": r["column"], "feature": r["feature"], "linf": r["linf"], "robust_all": r["robust"]}
        for m in sample_sizes:
            row[f"robust_m{m}"] = drift.robust(r["linf"], base[r["feature"]].n, m)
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
