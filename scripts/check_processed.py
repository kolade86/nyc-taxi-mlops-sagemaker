#!/usr/bin/env python3
"""Sanity-check the Glue output (processed/zone_hourly) with pandas.

    python scripts/check_processed.py                 # bucket from terraform output
    python scripts/check_processed.py --bucket NAME
    python scripts/check_processed.py --path ./out/zone_hourly   # local copy

Prints, per month: rows, zones, hours, total trips and the share of
zero-trip rows. Exits non-zero if any trip count is negative, any hour of the
month is missing, or the zone x hour grid is incomplete.

Reads only; needs s3:ListBucket and s3:GetObject on the data bucket.
"""

from __future__ import annotations

import argparse
import calendar
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TF_DIR = REPO_ROOT / "terraform" / "environments" / "dev"
PREFIX = "processed/zone_hourly"


def bucket_from_terraform() -> str:
    cmd = ["terraform", f"-chdir={TF_DIR}", "output", "-raw", "data_bucket_name"]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        sys.exit(f"Could not read data_bucket_name from terraform output; pass --bucket.\n{detail.strip()}")


def load(args) -> pd.DataFrame:
    """Read the whole partitioned dataset; year and month come from folder names."""
    if args.path:
        df = pd.read_parquet(args.path)
    else:
        from pyarrow import fs

        region = args.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        bucket = args.bucket or bucket_from_terraform()
        print(f"Reading s3://{bucket}/{PREFIX}/")
        df = pd.read_parquet(f"{bucket}/{PREFIX}", filesystem=fs.S3FileSystem(region=region))
    # Partition columns can come back as categories; make them plain ints
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


def check_month(year: int, month: int, part: pd.DataFrame) -> tuple[dict, list[str]]:
    """Summary statistics and a list of problems for one month."""
    days = calendar.monthrange(year, month)[1]
    expected_hours = pd.date_range(f"{year}-{month:02d}-01", periods=days * 24, freq="h")
    hours = pd.DatetimeIndex(pd.to_datetime(part["pickup_hour"]).unique())
    zones = part["zone_id"].nunique()

    stats = {
        "month": f"{year}-{month:02d}",
        "rows": len(part),
        "zones": zones,
        "hours": len(hours),
        "total_trips": int(part["trips"].sum()),
        "zero_share": float((part["trips"] == 0).mean()),
    }

    problems = []
    negative = int((part["trips"] < 0).sum())
    if negative:
        problems.append(f"{negative} rows with a negative trip count")
    missing = expected_hours.difference(hours)
    if len(missing):
        problems.append(f"{len(missing)} of {len(expected_hours)} hours missing, first {missing[0]}")
    extra = hours.difference(expected_hours)
    if len(extra):
        problems.append(f"{len(extra)} hours outside the month, first {extra[0]}")
    if len(part) != zones * len(expected_hours):
        problems.append(f"grid incomplete: {len(part)} rows, expected {zones} zones x {len(expected_hours)} hours")
    if part.duplicated(["zone_id", "pickup_hour"]).any():
        problems.append("duplicate (zone_id, pickup_hour) rows")
    return stats, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--bucket", help="data bucket name (default: terraform output data_bucket_name)")
    source.add_argument("--path", help="local directory with a copy of zone_hourly/ instead of S3")
    parser.add_argument("--region", help="bucket region (default: AWS_REGION or us-east-1)")
    args = parser.parse_args(argv)

    df = load(args)
    if df.empty:
        print("ERROR: no rows found", file=sys.stderr)
        return 1

    failures = []
    rows = []
    for (year, month), part in sorted(df.groupby(["year", "month"])):
        stats, problems = check_month(year, month, part)
        rows.append(stats)
        failures += [f"{stats['month']}: {p}" for p in problems]

    table = pd.DataFrame(rows)
    table["zero_share"] = table["zero_share"].map("{:.1%}".format)
    table["total_trips"] = table["total_trips"].map("{:,}".format)
    print(table.to_string(index=False))

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
