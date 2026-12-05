"""Drift baseline for the deployed model version: the one implementation.

Used by
    src/monitoring/baseline_lambda.py    automatically, when the endpoint
                                         reaches InService (EventBridge)
    scripts/setup_drift_baseline.py      by hand (fallback, --force rebuilds)

and read by the hourly drift check (drift_lambda.py).

Which data: the training + validation features of the pipeline run that
produced the version the endpoint serves, traced link by link so it can't be
another version's:

    endpoint -> endpoint config -> model <endpoint>-v<N>
             -> model package (must be version N of our group)
             -> ModelDataUrl s3://<artifacts>/pipeline/<name>/<execution>/models/...
             -> s3://<artifacts>/pipeline/<name>/<execution>/features/{train,validation}/

Each CSV row is the label followed by the 7 features (features.py writes
them so); the label is dropped, leaving the same 7 columns, in the same
order, as a captured request. Per feature the baseline stores the exact CDF
(drift.py), about 0.5 MB in all, at

    s3://<artifacts>/monitoring/baseline/v<N>/baseline.json

Pure Python (standard library; boto3 clients are passed in), so it runs in
Lambda without a layer.
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from typing import Callable, Mapping, Sequence

from botocore.exceptions import ClientError

import drift

# Model input columns in training order. Must equal FEATURES in
# src/pipeline/features.py (tests/test_baseline.py checks); repeated here
# because the Lambda package contains only src/monitoring.
FEATURES = (
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "PULocationID",
    "lag_24h",
    "lag_168h",
    "rolling_mean_7d",
)
DEFAULT_PREFIX = "monitoring/baseline/"
VERSION_IN_MODEL = re.compile(r"-v(\d+)$")
CHANNELS = ("train", "validation")

Log = Callable[..., None]


class BaselineError(RuntimeError):
    """The baseline can't be built for the deployed version. Raised, so the
    Lambda invocation fails and its error alarm emails the alerts topic."""


def baseline_key(version: int, prefix: str = DEFAULT_PREFIX) -> str:
    return f"{prefix.rstrip('/')}/v{version}/baseline.json"


def _quiet(decision: str, **details) -> None:
    pass


# ---- what is deployed, and which run trained it ------------------------------------


def resolve_source(sm, endpoint: str, group: str, artifacts_bucket: str) -> dict:
    """The version the endpoint serves now, and the pipeline run that trained it.

    Returns {status, config, model, version, package_arn, run_prefix}. Raises
    BaselineError if any link in the chain doesn't match, rather than guess.
    """
    ep = sm.describe_endpoint(EndpointName=endpoint)
    config_name = ep["EndpointConfigName"]
    variants = sm.describe_endpoint_config(EndpointConfigName=config_name)["ProductionVariants"]
    if len(variants) != 1:
        raise BaselineError(f"{config_name} has {len(variants)} variants; expected 1 (the deployment Lambda's layout)")
    model_name = variants[0]["ModelName"]
    match = VERSION_IN_MODEL.search(model_name)
    if not match or model_name != f"{endpoint}-v{match.group(1)}":
        raise BaselineError(f"model {model_name} is not named {endpoint}-v<N>; can't tell which version it is")
    version = int(match.group(1))

    model = sm.describe_model(ModelName=model_name)
    container = model.get("PrimaryContainer") or (model.get("Containers") or [{}])[0]
    package_arn = container.get("ModelPackageName")
    if not package_arn:
        raise BaselineError(f"model {model_name} was not created from a model package")
    package = sm.describe_model_package(ModelPackageName=package_arn)
    if package.get("ModelPackageGroupName") != group or int(package.get("ModelPackageVersion", -1)) != version:
        raise BaselineError(
            f"model {model_name} points to {package_arn} (group {package.get('ModelPackageGroupName')}, "
            f"version {package.get('ModelPackageVersion')}); expected version {version} of {group}"
        )

    model_data = package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    run_prefix, found, _ = model_data.partition("/models/")
    if not found or not run_prefix.startswith(f"s3://{artifacts_bucket}/pipeline/"):
        raise BaselineError(
            f"version {version}'s model data {model_data} is not under s3://{artifacts_bucket}/pipeline/<name>/<execution>/models/"
        )
    return {
        "status": ep["EndpointStatus"],
        "config": config_name,
        "model": model_name,
        "version": version,
        "package_arn": package_arn,
        "run_prefix": run_prefix,
    }


# ---- building ------------------------------------------------------------------------


def read_features(*csv_files: bytes) -> dict[str, list[float]]:
    """Feature columns from label-first CSVs (no header), label dropped."""
    columns: dict[str, list[float]] = {f: [] for f in FEATURES}
    width = 1 + len(FEATURES)
    for index, raw in enumerate(csv_files):
        for line, row in enumerate(csv.reader(io.StringIO(raw.decode("utf-8"))), 1):
            if not row:
                continue
            if len(row) != width:
                raise BaselineError(f"features file {index + 1}, line {line}: {len(row)} columns, expected {width} (label + features)")
            try:
                values = [float(v) for v in row[1:]]
            except ValueError as error:
                raise BaselineError(f"features file {index + 1}, line {line}: {error}") from None
            for feature, value in zip(FEATURES, values):
                columns[feature].append(value)
    if not columns[FEATURES[0]]:
        raise BaselineError("the training features are empty")
    return columns


def build_baseline(columns: Mapping[str, Sequence[float]], version: int, model: str, source: str) -> dict:
    """The baseline document (columns: a mapping or DataFrame of the FEATURES)."""
    return {
        "version": version,
        "model": model,
        "source": source,
        "created": datetime.now(timezone.utc).isoformat(),
        "rows": len(columns[FEATURES[0]]),
        # Column i of a captured request is columns[i]: training order, no label
        "columns": list(FEATURES),
        "features": {f: drift.Cdf.of(columns[f]).to_json() for f in FEATURES},
        "distance": {"method": "linf_robust", "c_alpha": drift.C_ALPHA, "threshold": drift.THRESHOLD},
    }


def baseline_exists(s3, bucket: str, key: str) -> bool:
    """List, not HEAD: ListBucket on monitoring/baseline/ is all it needs, and
    a missing key is an empty listing rather than a 403/404 to tell apart."""
    response = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return any(obj["Key"] == key for obj in response.get("Contents", []))


def _write(s3, bucket: str, key: str, body: bytes, overwrite: bool) -> bool:
    """Write the baseline; False if it appeared meanwhile (S3 conditional
    write, so two concurrent builds can't both write)."""
    extra = {} if overwrite else {"IfNoneMatch": "*"}
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", **extra)
    except ClientError as error:
        if error.response["Error"]["Code"] in ("PreconditionFailed", "412"):
            return False
        raise
    return True


def ensure_baseline(s3, source: dict, bucket: str, prefix: str = DEFAULT_PREFIX,
                    force: bool = False, log: Log = _quiet) -> dict:
    """Build the baseline for source (from resolve_source) unless it exists.

    Returns {action: "exists" | "built", version, key, uri, ...}; "built"
    also carries the baseline document.
    """
    version = source["version"]
    key = baseline_key(version, prefix)
    uri = f"s3://{bucket}/{key}"
    result = {"version": version, "model": source["model"], "key": key, "uri": uri}

    if not force and baseline_exists(s3, bucket, key):
        log("nothing to do: baseline exists", version=version, baseline=uri)
        return {"action": "exists", **result}

    run_bucket, _, run_key = source["run_prefix"][len("s3://"):].partition("/")
    files = [f"{run_key}/features/{c}/{c}.csv" for c in CHANNELS]
    log("building baseline", version=version, model=source["model"], package=source["package_arn"],
        features=[f"s3://{run_bucket}/{k}" for k in files], force=force)
    raw = []
    for file_key in files:
        try:
            raw.append(s3.get_object(Bucket=run_bucket, Key=file_key)["Body"].read())
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                raise BaselineError(f"version {version}'s training features are missing: s3://{run_bucket}/{file_key}") from None
            raise

    baseline = build_baseline(read_features(*raw), version, source["model"],
                              f"{source['run_prefix']}/features/{{train,validation}}")
    body = json.dumps(baseline).encode()
    if not _write(s3, bucket, key, body, overwrite=force):
        log("nothing to do: baseline written meanwhile by another build", version=version, baseline=uri)
        return {"action": "exists", **result}

    log("baseline built", version=version, rows=baseline["rows"], bytes=len(body), baseline=uri)
    return {"action": "built", "rows": baseline["rows"], "bytes": len(body), "baseline": baseline, **result}
