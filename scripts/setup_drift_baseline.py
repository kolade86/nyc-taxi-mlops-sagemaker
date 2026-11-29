#!/usr/bin/env python3
"""Build the drift baseline for the deployed model version.

    python scripts/setup_drift_baseline.py           # deployed version, skip if it exists
    python scripts/setup_drift_baseline.py --force   # rebuild

Run after the endpoint is InService, and again after each new version is
deployed (the drift Lambda looks for the baseline of whatever version the
endpoint serves and skips with a message if there is none).

The baseline is built from the training + validation features of the
pipeline run that produced the deployed version
(s3://<artifacts>/pipeline/<name>/<execution>/features/{train,validation}),
label column removed: the same 7 columns, in the same order, as the
captured requests. Per feature it stores the exact CDF (distinct values and
cumulative counts, src/monitoring/drift.py), about 0.5 MB for all features.

Writes s3://<artifacts>/monitoring/baseline/v<N>/baseline.json. Replaces the
Model Monitor baselining job (Model Monitor is closed to new customers; see
docs/monitoring.md).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "monitoring"))

import drift  # noqa: E402
from endpoint_info import deployed, from_terraform, region  # noqa: E402
from month_features import F  # noqa: E402


def deployed_run(sm, endpoint: str) -> tuple[int, str, str]:
    """(version, model name, s3://<artifacts>/pipeline/<name>/<execution>) of the deployed version."""
    state = deployed(sm, endpoint)
    if not state or state["status"] != "InService":
        sys.exit(f"Endpoint {endpoint} is not InService ({state and state['status']}). Run scripts/watch_endpoint.py first.")
    model = sm.describe_model(ModelName=state["model"])
    container = model.get("PrimaryContainer") or model["Containers"][0]
    package = sm.describe_model_package(ModelPackageName=container["ModelPackageName"])
    model_data = package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    return state["version"], state["model"], model_data.split("/models/", 1)[0]


def training_features(train_csv: bytes, validation_csv: bytes) -> pd.DataFrame:
    """Training + validation rows without the label (first column), named by feature."""
    parts = [pd.read_csv(io.BytesIO(raw), header=None) for raw in (train_csv, validation_csv)]
    features = pd.concat(parts, ignore_index=True).iloc[:, 1:]
    features.columns = F.FEATURES
    return features


def build_baseline(features: pd.DataFrame, version: int, model: str, source: str) -> dict:
    return {
        "version": version,
        "model": model,
        "source": source,
        "created": datetime.now(timezone.utc).isoformat(),
        "rows": len(features),
        # Column i of a captured request is columns[i]: training order, no label
        "columns": list(F.FEATURES),
        "features": {f: drift.Cdf.of(features[f].tolist()).to_json() for f in F.FEATURES},
        "distance": {"method": "linf_robust", "c_alpha": drift.C_ALPHA, "threshold": drift.THRESHOLD},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even if the baseline exists")
    parser.add_argument("--endpoint")
    parser.add_argument("--artifacts-bucket")
    parser.add_argument("--region")
    args = parser.parse_args(argv)

    endpoint = from_terraform(args.endpoint, "endpoint_name")
    artifacts = from_terraform(args.artifacts_bucket, "artifacts_bucket_name")
    session = boto3.Session(region_name=region(args.region))
    sm, s3 = session.client("sagemaker"), session.client("s3")

    version, model, run_prefix = deployed_run(sm, endpoint)
    key = f"monitoring/baseline/v{version}/baseline.json"
    print(f"Deployed: version {version} ({model}); run {run_prefix}")
    if not args.force:
        try:
            s3.head_object(Bucket=artifacts, Key=key)
            print(f"Baseline exists: s3://{artifacts}/{key} (use --force to rebuild)")
            return 0
        except s3.exceptions.ClientError:
            pass

    bucket, _, prefix = run_prefix[len("s3://"):].partition("/")
    raw = [s3.get_object(Bucket=bucket, Key=f"{prefix}/features/{c}/{c}.csv")["Body"].read() for c in ("train", "validation")]
    features = training_features(*raw)
    baseline = build_baseline(features, version, model, f"{run_prefix}/features/{{train,validation}}")
    body = json.dumps(baseline).encode()
    s3.put_object(Bucket=artifacts, Key=key, Body=body, ContentType="application/json")

    print(f"Baseline: {baseline['rows']:,} rows, {len(body) / 1e6:.2f} MB -> s3://{artifacts}/{key}")
    for f in F.FEATURES:
        cdf = drift.Cdf.from_json(baseline["features"][f])
        print(f"  {f:<16} {len(cdf.values):6,} distinct values, mean {cdf.mean():8.3f}")
    print("The hourly drift check now uses it. Run one now: python scripts/run_drift_check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
