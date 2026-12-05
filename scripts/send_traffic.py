#!/usr/bin/env python3
"""Send feature rows from one month to the endpoint, one request per row.

    python scripts/send_traffic.py --month 2026-09               # normal traffic
    python scripts/send_traffic.py --month 2026-01 --rows 2000   # drift traffic
    python scripts/send_traffic.py --month 2026-09 --zone 161 --start "2026-09-15 07:00" --rows 6

Features are built with the pipeline's features.py from processed/zone_hourly
(see month_features.py): 2026-09 gets its lags from August, like the
pipeline's test set; 2026-01 stands alone (its first ~8 days have no full lag
history and are dropped).

Rows are drawn at random across the month (seeded), not taken from the top:
the file is ordered by zone and hour, so its first rows are all zone 1 at
night, which would look like drift even for a normal month.

One row per request: each request becomes one data capture record (the drift
check also handles multi-row requests, but one row each keeps it simple). At the default 5 requests/second, 1,000 rows
take about 3.5 minutes.

Each request carries an inference ID naming the zone and hour it forecasts,
"<zone>|<pickup hour>" (src/monitoring/ground_truth.py), sent as
InvokeEndpoint's InferenceId. Data capture stores it with the request and
response, and the model-quality check joins on it with the actual trips.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone

import boto3
import pandas as pd

from endpoint_info import from_terraform, region
from month_features import REPO_ROOT, F, ProcessedData, month_features

sys.path.insert(0, str(REPO_ROOT / "src" / "monitoring"))
from ground_truth import inference_id  # noqa: E402


def select_rows(rows: pd.DataFrame, n: int, zone: int | None = None, start: str | None = None,
                seed: int = 0) -> pd.DataFrame:
    """Up to n rows: optionally one zone and/or from a start hour; random
    across the month (seeded) unless a start is given, then in time order."""
    if zone is not None:
        rows = rows[rows["PULocationID"] == zone]
    if start:
        rows = rows[rows["pickup_hour"] >= pd.Timestamp(start)].sort_values(["pickup_hour", "PULocationID"])
        return rows.head(n).reset_index(drop=True)
    if len(rows) > n:
        rows = rows.sample(n, random_state=seed)
    return rows.reset_index(drop=True)


def payload_lines(rows: pd.DataFrame) -> list[str]:
    """One headerless CSV line per row: the 7 features in training order, no label.

    Written with the same to_csv call as the training files (features.py), so
    values look identical (5.0, not 5). Keeping the format identical means
    the captures parse exactly like the training data the baseline came from.
    """
    return rows[F.FEATURES].to_csv(header=False, index=False, lineterminator="\n").splitlines()


# Data capture stamps a request a moment after it was sent, so a window that
# ends at the last send time missed the final request (1,999 of 2,000 in the
# 2026-12-05 demo). 60 s covers that with room to spare and is far too short
# for other traffic to matter in the demo.
WINDOW_END_PAD = timedelta(seconds=60)


def check_window_args(first_send: datetime, last_send: datetime) -> str:
    """--start/--end for the checks: from the first send (whole second) to
    the last send plus WINDOW_END_PAD."""
    start = first_send.replace(microsecond=0)
    end = last_send.replace(microsecond=0) + WINDOW_END_PAD
    return f"--start {start:%Y-%m-%dT%H:%M:%SZ} --end {end:%Y-%m-%dT%H:%M:%SZ}"


def inference_ids(rows: pd.DataFrame) -> list[str]:
    """One "<zone>|<pickup hour>" per row: what that request forecasts."""
    return [inference_id(z, h) for z, h in zip(rows["PULocationID"], rows["pickup_hour"])]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", required=True, help="YYYY-MM: 2026-09 for normal traffic, 2026-01 for drift")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--rate", type=float, default=5.0, help="requests per second (default 5)")
    parser.add_argument("--zone", type=int, help="only this pickup zone (e.g. 161 Midtown Center)")
    parser.add_argument("--start", help='only hours from this time on, e.g. "2026-09-15 07:00"')
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processed-dir", help="local processed/zone_hourly copy (default: S3)")
    parser.add_argument("--bucket", help="data bucket (default: terraform output data_bucket_name)")
    parser.add_argument("--endpoint", help="default: terraform output endpoint_name")
    parser.add_argument("--region")
    parser.add_argument("--dry-run", action="store_true", help="print the first payloads, call nothing")
    args = parser.parse_args(argv)

    source = (ProcessedData(local_dir=args.processed_dir) if args.processed_dir
              else ProcessedData(bucket=from_terraform(args.bucket, "data_bucket_name"), region=args.region))
    rows = select_rows(month_features(args.month, source), args.rows, args.zone, args.start, args.seed)
    if rows.empty:
        sys.exit("No rows match --zone/--start for that month.")
    print(f"{len(rows):,} rows from {args.month}"
          + (f", zone {args.zone}" if args.zone else "") + (f", from {args.start}" if args.start else ""))

    lines, ids = payload_lines(rows), inference_ids(rows)
    if args.dry_run:
        for (_, row), line, rid in list(zip(rows.iterrows(), lines, ids))[:5]:
            print(f"  {rid:<24} {line}   (actual {int(row['trips'])})")
        return 0

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    runtime = boto3.client("sagemaker-runtime", region_name=region(args.region))
    interval = 1.0 / args.rate
    print(f"Sending to {endpoint} at {args.rate:g}/s (about {len(rows) / args.rate / 60:.1f} min)")
    errors, abs_err, started = 0, 0.0, time.time()
    window_start = datetime.now(timezone.utc).replace(microsecond=0)
    for i, (line, rid, actual) in enumerate(zip(lines, ids, rows["trips"]), 1):
        t0 = time.time()
        try:
            response = runtime.invoke_endpoint(EndpointName=endpoint, ContentType="text/csv", Body=line,
                                               InferenceId=rid)
            abs_err += abs(float(response["Body"].read().decode().strip()) - actual)
        except Exception as exc:  # keep going; report at the end
            errors += 1
            if errors <= 3:
                print(f"  request {i} failed: {exc}")
        if i % 100 == 0 or i == len(rows):
            print(f"  {i:,}/{len(rows):,} sent, {errors} errors")
        time.sleep(max(0.0, interval - (time.time() - t0)))
    ok = len(rows) - errors
    print(f"Done in {(time.time() - started) / 60:.1f} min: {ok:,} ok, {errors} failed"
          + (f", MAE vs actual {abs_err / ok:.2f}" if ok else ""))
    print("Captured under s3://<artifacts>/datacapture/ (files appear a few minutes later).")
    span = check_window_args(window_start, datetime.now(timezone.utc))
    print("Checks on exactly this traffic (wait ~3 minutes first):\n"
          f"  python scripts/run_drift_check.py {span}\n"
          f"  python scripts/run_quality_check.py {span}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
