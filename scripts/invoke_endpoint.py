#!/usr/bin/env python3
"""Send test rows to the endpoint and print predictions next to actual trips.

    python scripts/invoke_endpoint.py                 # first 10 rows
    python scripts/invoke_endpoint.py --rows 25 --random
    python scripts/invoke_endpoint.py --zone 161 --start "2026-09-15 07:00" --rows 6   # Midtown rush hour
    python scripts/invoke_endpoint.py --test-uri s3://.../test_with_header/test.csv

By default the rows come from the September test file of the pipeline run
that produced the deployed version: endpoint -> model -> model package ->
its model artifact path s3://<artifacts>/pipeline/<name>/<execution>/models/...
-> .../<execution>/features/test_with_header/test.csv. The features are sent
in training order without the label, as headerless CSV.

One request per row, each with an inference ID "<zone>|<pickup hour>"
(InvokeEndpoint's InferenceId), so data capture records which zone-hour it
forecasts and the model-quality check can join it with the actual trips.
"""

from __future__ import annotations

import argparse
import io
import re
import sys

import boto3
import pandas as pd

from endpoint_info import deployed, from_terraform, region
from month_features import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src" / "monitoring"))
from ground_truth import inference_id  # noqa: E402

NON_FEATURE_COLUMNS = ("pickup_hour", "trips")  # same as src/pipeline/evaluate.py


def test_file_for_deployed_version(sm, endpoint: str) -> str:
    state = deployed(sm, endpoint)
    if state is None:
        sys.exit(f"Endpoint {endpoint} does not exist. Approve a version first (scripts/approve_model.py).")
    model = sm.describe_model(ModelName=state["model"])
    container = model.get("PrimaryContainer") or model["Containers"][0]
    package = sm.describe_model_package(ModelPackageName=container["ModelPackageName"])
    model_data = package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    if "/models/" not in model_data:
        sys.exit(f"Unexpected model artifact path {model_data}; pass --test-uri.")
    return model_data.split("/models/", 1)[0] + "/features/test_with_header/test.csv"


def read_csv(uri: str, s3) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bucket, key = uri[len("s3://"):].split("/", 1)
        return pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    return pd.read_csv(uri)


def payload(rows: pd.DataFrame) -> str:
    """Headerless CSV of the feature columns, in file (= training) order."""
    features = rows[[c for c in rows.columns if c not in NON_FEATURE_COLUMNS]]
    return features.to_csv(header=False, index=False, lineterminator="\n")  # not \r\n on Windows


def choose_rows(test: pd.DataFrame, n: int, zone: int | None = None, start: str | None = None,
                random: bool = False) -> pd.DataFrame:
    """Filter by zone and start hour, then take the first (or random) n rows in time order."""
    if zone is not None:
        test = test[test["PULocationID"] == zone]
    if start:
        hours = pd.to_datetime(test["pickup_hour"])
        test = test[hours >= pd.Timestamp(start)].assign(_h=hours).sort_values(["_h", "PULocationID"]).drop(columns="_h")
    if random and len(test) > n:
        return test.sample(n)
    return test.head(n)


def row_ids(rows: pd.DataFrame) -> list[str]:
    """Inference ID per row: "<zone>|<pickup hour>"."""
    return [inference_id(z, pd.Timestamp(h)) for z, h in zip(rows["PULocationID"], rows["pickup_hour"])]


def parse_predictions(body: str) -> list[float]:
    """Built-in XGBoost answers with comma- or newline-separated numbers."""
    return [float(x) for x in re.split(r"[,\s]+", body.strip()) if x]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", help="default: terraform output endpoint_name")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--random", action="store_true", help="random rows instead of the first ones")
    parser.add_argument("--zone", type=int, help="only this pickup zone, e.g. 161 (Midtown Center)")
    parser.add_argument("--start", help='only hours from this time on, e.g. "2026-09-15 07:00"')
    parser.add_argument("--test-uri", help="S3 URI or local path of a test_with_header CSV")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    session = boto3.Session(region_name=region(args.region))
    sm, s3, runtime = session.client("sagemaker"), session.client("s3"), session.client("sagemaker-runtime")

    uri = args.test_uri or test_file_for_deployed_version(sm, endpoint)
    rows = choose_rows(read_csv(uri, s3), args.rows, args.zone, args.start, args.random)
    if rows.empty:
        sys.exit("No rows match --zone/--start in the test file.")
    print(f"{len(rows)} rows from {uri}"
          + (f", zone {args.zone}" if args.zone else "") + (f", from {args.start}" if args.start else ""))

    predictions = []
    for i, rid in enumerate(row_ids(rows)):
        response = runtime.invoke_endpoint(EndpointName=endpoint, ContentType="text/csv", Accept="text/csv",
                                           Body=payload(rows.iloc[[i]]), InferenceId=rid)
        values = parse_predictions(response["Body"].read().decode("utf-8"))
        if len(values) != 1:
            sys.exit(f"Got {len(values)} predictions for 1 row ({rid}): {values}")
        predictions += values

    table = pd.DataFrame(
        {
            "pickup_hour": rows["pickup_hour"].values,
            "zone": rows["PULocationID"].values,
            "actual": rows["trips"].values,
            "predicted": [round(p, 1) for p in predictions],
            "baseline": rows["lag_168h"].values,
        }
    )
    print(table.to_string(index=False))
    model_mae = (table["actual"] - pd.Series(predictions)).abs().mean()
    baseline_mae = (table["actual"] - table["baseline"]).abs().mean()
    print(f"\nOn these {len(rows)} rows: model MAE {model_mae:.2f}, baseline MAE {baseline_mae:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
