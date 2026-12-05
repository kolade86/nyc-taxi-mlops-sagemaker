#!/usr/bin/env python3
"""Build the model-quality ground truth: actual trips per zone and hour.

    python scripts/build_ground_truth.py              # test + drift months -> S3
    python scripts/build_ground_truth.py --dry-run    # build and summarise, write nothing
    python scripts/build_ground_truth.py --out-dir gt # write locally instead

Run once per session after the Glue job (runbook step 8). Reads the
processed Glue output (processed/zone_hourly) for every month in
config/data.yaml and writes one compact file per month the endpoint is
asked about (roles test and drift: 2026-09 and 2026-01) to

    s3://<artifacts>/monitoring/ground_truth/<YYYY-MM>.json   (about 0.6 MB each)

Format and lookup: src/monitoring/ground_truth.py. Zones are zero-filled
across all processed months, exactly like the features (features.complete_grid),
so every zone a request can name has a full row of hours.

Why a script and not a pipeline step: ground truth belongs to serving, not
training. January isn't in the pipeline at all, and in production actuals
arrive on their own schedule (a job run when new TLC data is published),
not when a model is trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "monitoring"))

import ground_truth as G  # noqa: E402
from endpoint_info import from_terraform, region  # noqa: E402
from month_features import PREFIX, F, ProcessedData  # noqa: E402

SERVING_ROLES = ("test", "drift")


def config_months() -> tuple[list[str], list[str]]:
    """(all months, months the endpoint is asked about) from config/data.yaml."""
    import yaml

    config = yaml.safe_load((REPO_ROOT / "config" / "data.yaml").read_text(encoding="utf-8"))
    months = [(f"{m['year']:04d}-{m['month']:02d}", m["role"]) for m in config["months"]]
    return [m for m, _ in months], [m for m, role in months if role in SERVING_ROLES]


def build(source: ProcessedData, all_months: list[str], serve_months: list[str], source_label: str) -> list[dict]:
    loaded = {F.parse_month(m): source.load(*F.parse_month(m)) for m in all_months}
    grid = F.complete_grid(loaded)  # zero-filled, zones = every zone seen in any month
    built = datetime.now(timezone.utc).isoformat()
    docs = []
    for month in serve_months:
        year, mon = F.parse_month(month)
        hours = F.month_hours(year, mon)
        part = grid[(grid["pickup_hour"].dt.year == year) & (grid["pickup_hour"].dt.month == mon)]
        zones = {int(z): g.sort_values("pickup_hour")[F.LABEL].tolist() for z, g in part.groupby("zone_id")}
        docs.append(G.build_doc(month, hours[0].to_pydatetime(), len(hours), zones,
                                f"{source_label}/year={year}/month={mon}/", built))
    return docs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--months", help="comma-separated YYYY-MM to write (default: test and drift months)")
    parser.add_argument("--processed-dir", help="local processed/zone_hourly copy (default: S3)")
    parser.add_argument("--bucket", help="data bucket (default: terraform output data_bucket_name)")
    parser.add_argument("--artifacts-bucket", help="default: terraform output artifacts_bucket_name")
    parser.add_argument("--out-dir", help="write the files here instead of S3")
    parser.add_argument("--dry-run", action="store_true", help="build and summarise, write nothing")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    all_months, serve_months = config_months()
    if args.months:
        serve_months = args.months.split(",")
        all_months = sorted(set(all_months) | set(serve_months))
    if args.processed_dir:
        source, label = ProcessedData(local_dir=args.processed_dir), args.processed_dir
    else:
        bucket = from_terraform(args.bucket, "data_bucket_name")
        source, label = ProcessedData(bucket=bucket, region=region(args.region)), f"s3://{bucket}/{PREFIX}"

    docs = build(source, all_months, serve_months, label)
    s3 = None
    if not (args.dry_run or args.out_dir):
        artifacts = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
        s3 = boto3.Session(region_name=region(args.region)).client("s3")
    for doc in docs:
        body = json.dumps(doc, separators=(",", ":")).encode()
        trips = sum(sum(c) for c in doc["zones"].values())
        where = "(dry run, not written)"
        if args.out_dir:
            path = Path(args.out_dir, f"{doc['month']}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            where = str(path)
        elif s3:
            key = G.key(doc["month"])
            s3.put_object(Bucket=artifacts, Key=key, Body=body, ContentType="application/json")
            where = f"s3://{artifacts}/{key}"
        print(f"{doc['month']}: {len(doc['zones'])} zones x {doc['hours']} hours, {trips:,} trips, "
              f"{len(body) / 1e6:.2f} MB -> {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
