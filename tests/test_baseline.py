"""Automatic drift baseline: src/monitoring/baseline.py (shared), the
baseline Lambda (baseline_lambda.py) and the manual fallback script
(scripts/setup_drift_baseline.py), on in-memory fakes of S3 and SageMaker.
"""

import io
import json
import logging
import random
import re
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

import baseline as B
import baseline_lambda as L
import drift
import drift_lambda
import features as F
import setup_drift_baseline as S

ROOT = Path(__file__).resolve().parent.parent
EP = "nyc-taxi-mlops-dev-zone-demand"
GROUP = EP
BUCKET = "nyc-taxi-mlops-dev-000000000000-artifacts"
REGION_ARN = "arn:aws:sagemaker:us-east-1:000000000000"


def run_prefix(version):
    return f"s3://{BUCKET}/pipeline/{EP}/exec-{version}"


# ---- fakes ------------------------------------------------------------------------------


def not_found(op, message="missing", code="NoSuchKey"):
    return ClientError({"Error": {"Code": code, "Message": message}}, op)


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.gets: list[str] = []
        self.puts: list[dict] = []
        self.fail_put: ClientError | None = None

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        self.puts.append({"Key": Key, "IfNoneMatch": IfNoneMatch})
        if self.fail_put:
            raise self.fail_put
        if IfNoneMatch == "*" and Key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed", "Message": "At least one of the pre-conditions you specified did not hold"}}, "PutObject")
        self.objects[Key] = Body

    def get_object(self, Bucket, Key):
        self.gets.append(Key)
        if Key not in self.objects:
            raise not_found("GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))[:MaxKeys]
        return {"Contents": [{"Key": k} for k in keys]} if keys else {"KeyCount": 0}


class FakeSageMaker:
    """Endpoint serving <EP>-v<version>; knobs to break each link of the chain."""

    def __init__(self, version=1, status="InService", exists=True, model_name=None,
                 package_version=None, package_group=GROUP, model_data=None):
        self.version, self.status, self.exists = version, status, exists
        self.model_name = model_name or f"{EP}-v{version}"
        self.package_version = package_version or version
        self.package_group = package_group
        self.model_data = model_data or f"{run_prefix(version)}/models/pipelines-abc-Train/output/model.tar.gz"
        self.config = f"{EP}-v{version}-20261205-101500"
        self.calls = []

    def describe_endpoint(self, EndpointName):
        self.calls.append("DescribeEndpoint")
        if not self.exists:
            raise not_found("DescribeEndpoint", f'Could not find endpoint "{EndpointName}".', "ValidationException")
        return {"EndpointName": EndpointName, "EndpointConfigName": self.config, "EndpointStatus": self.status}

    def describe_endpoint_config(self, EndpointConfigName):
        self.calls.append("DescribeEndpointConfig")
        return {"ProductionVariants": [{"VariantName": "AllTraffic", "ModelName": self.model_name}]}

    def describe_model(self, ModelName):
        self.calls.append("DescribeModel")
        arn = f"{REGION_ARN}:model-package/{self.package_group}/{self.package_version}"
        return {"ModelName": ModelName, "Containers": [{"ModelPackageName": arn}]}

    def describe_model_package(self, ModelPackageName):
        self.calls.append("DescribeModelPackage")
        return {
            "ModelPackageArn": ModelPackageName,
            "ModelPackageGroupName": self.package_group,
            "ModelPackageVersion": self.package_version,
            "InferenceSpecification": {"Containers": [{"ModelDataUrl": self.model_data}]},
        }


# ---- data -------------------------------------------------------------------------------


def feature_rows(n, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        hour, dow = rng.randrange(24), rng.randrange(7)
        lag = rng.randrange(0, 60)
        rows.append([rng.randrange(0, 80), hour, dow, int(dow >= 5), rng.randrange(1, 264), lag,
                     rng.randrange(0, 60), round(lag * 0.9 + rng.random(), 6)])
    return rows


def csv_bytes(rows):
    return "".join(",".join(str(v) for v in row) + "\n" for row in rows).encode()


def put_run(s3, version, train_rows=600, validation_rows=150):
    key = f"pipeline/{EP}/exec-{version}/features"
    train, validation = feature_rows(train_rows, version), feature_rows(validation_rows, 100 + version)
    s3.objects[f"{key}/train/train.csv"] = csv_bytes(train)
    s3.objects[f"{key}/validation/validation.csv"] = csv_bytes(validation)
    return train + validation


def event(version=1, status="IN_SERVICE", endpoint=EP, config=None):
    return {
        "version": "0",
        "detail-type": "SageMaker Endpoint State Change",
        "source": "aws.sagemaker",
        "resources": [f"{REGION_ARN}:endpoint/{endpoint.lower()}"],
        "detail": {
            "EndpointName": endpoint,
            "EndpointArn": f"{REGION_ARN}:endpoint/{endpoint.lower()}",
            "EndpointConfigName": config or f"{EP}-v{version}-20261205-101500",
            "EndpointStatus": status,
        },
    }


@pytest.fixture
def env(monkeypatch):
    for k, v in {"ENDPOINT_NAME": EP, "MODEL_PACKAGE_GROUP": GROUP, "ARTIFACTS_BUCKET": BUCKET,
                 "BASELINE_PREFIX": "monitoring/baseline/"}.items():
        monkeypatch.setenv(k, v)


def decisions(caplog):
    return [json.loads(r.getMessage())["decision"] for r in caplog.records if r.name == "root"]


# ---- shared implementation ------------------------------------------------------------


def test_feature_order_matches_the_pipeline():
    assert list(B.FEATURES) == F.FEATURES


def test_read_features_drops_the_label():
    rows = feature_rows(50, 1)
    columns = B.read_features(csv_bytes(rows[:30]), csv_bytes(rows[30:]))
    assert list(columns) == list(B.FEATURES)
    for i, feature in enumerate(B.FEATURES, start=1):
        assert columns[feature] == [float(r[i]) for r in rows]


def test_read_features_rejects_wrong_width():
    with pytest.raises(B.BaselineError, match="line 2: 3 columns, expected 8"):
        B.read_features(csv_bytes(feature_rows(1, 1)) + b"1,2,3\n")


def test_baseline_key_matches_the_drift_check():
    assert B.baseline_key(3) == "monitoring/baseline/v3/baseline.json"
    assert B.baseline_key(3, "monitoring/baseline") == B.baseline_key(3, "monitoring/baseline/")


# ---- Lambda: builds for a new version ------------------------------------------------------


def test_new_version_builds_its_baseline(env, caplog):
    caplog.set_level(logging.INFO)
    s3, sm = FakeS3(), FakeSageMaker(version=1)
    rows = put_run(s3, 1)

    result = L.handler(event(1), s3=s3, sm=sm)

    key = "monitoring/baseline/v1/baseline.json"
    assert result["action"] == "built" and result["version"] == 1 and result["key"] == key
    assert result["rows"] == len(rows) and "baseline" not in result
    # read only version 1's two feature files
    assert s3.gets == [f"pipeline/{EP}/exec-1/features/train/train.csv",
                       f"pipeline/{EP}/exec-1/features/validation/validation.csv"]
    assert s3.puts == [{"Key": key, "IfNoneMatch": "*"}]  # never replaces an existing baseline

    saved = json.loads(s3.objects[key])
    assert saved["version"] == 1 and saved["model"] == f"{EP}-v1" and saved["rows"] == len(rows)
    assert saved["columns"] == F.FEATURES
    assert saved["source"] == f"{run_prefix(1)}/features/{{train,validation}}"
    for i, feature in enumerate(F.FEATURES, start=1):
        assert drift.Cdf.from_json(saved["features"][feature]) == drift.Cdf.of(r[i] for r in rows)

    # the drift check can load it
    loaded = drift_lambda.load_baseline(s3, BUCKET, key)
    assert set(loaded["cdfs"]) == set(F.FEATURES)

    assert decisions(caplog) == ["event received", "deployed version resolved", "building baseline", "baseline built"]


def test_api_spelling_of_the_status_is_accepted_too(env):
    s3, sm = FakeS3(), FakeSageMaker(version=1)
    put_run(s3, 1)
    assert L.handler(event(1, status="InService"), s3=s3, sm=sm)["action"] == "built"


def test_update_to_a_newer_version_builds_that_version(env):
    s3 = FakeS3()
    put_run(s3, 1), put_run(s3, 2)
    L.handler(event(1), s3=s3, sm=FakeSageMaker(version=1))
    result = L.handler(event(2), s3=s3, sm=FakeSageMaker(version=2))
    assert result["action"] == "built" and result["key"] == "monitoring/baseline/v2/baseline.json"
    assert json.loads(s3.objects["monitoring/baseline/v2/baseline.json"])["source"].startswith(run_prefix(2))
    assert "monitoring/baseline/v1/baseline.json" in s3.objects  # untouched


def test_late_event_uses_what_the_endpoint_serves_now(env, caplog):
    """An event for v1's config arriving after the endpoint moved to v2 must
    not build (or label) a baseline as v1."""
    caplog.set_level(logging.INFO)
    s3 = FakeS3()
    put_run(s3, 1), put_run(s3, 2)
    result = L.handler(event(1), s3=s3, sm=FakeSageMaker(version=2))
    assert result["version"] == 2 and set(k for k in s3.objects if k.startswith("monitoring/")) == {"monitoring/baseline/v2/baseline.json"}
    assert "endpoint config changed since the event; using the current one" in decisions(caplog)


# ---- idempotent ----------------------------------------------------------------------------


def test_existing_baseline_is_skipped(env, caplog):
    caplog.set_level(logging.INFO)
    s3, sm = FakeS3(), FakeSageMaker(version=1)
    put_run(s3, 1)
    s3.objects["monitoring/baseline/v1/baseline.json"] = b'{"existing": true}'

    result = L.handler(event(1), s3=s3, sm=sm)

    assert result["action"] == "exists"
    assert s3.gets == [] and s3.puts == []  # no features read, nothing written
    assert s3.objects["monitoring/baseline/v1/baseline.json"] == b'{"existing": true}'
    assert decisions(caplog)[-1] == "nothing to do: baseline exists"


def test_rollback_to_a_version_with_a_baseline_changes_nothing(env):
    s3 = FakeS3()
    put_run(s3, 1)
    assert L.handler(event(1), s3=s3, sm=FakeSageMaker(version=1))["action"] == "built"
    before = dict(s3.objects)
    assert L.handler(event(1), s3=s3, sm=FakeSageMaker(version=1))["action"] == "exists"
    assert s3.objects == before


def test_concurrent_build_does_not_overwrite(env):
    """Another invocation wrote the baseline between the check and the write."""
    s3, sm = FakeS3(), FakeSageMaker(version=1)
    put_run(s3, 1)
    real_list = s3.list_objects_v2
    s3.list_objects_v2 = lambda **kw: (s3.objects.__setitem__("monitoring/baseline/v1/baseline.json", b"other"), {"KeyCount": 0})[1]
    assert L.handler(event(1), s3=s3, sm=sm)["action"] == "exists"
    assert s3.objects["monitoring/baseline/v1/baseline.json"] == b"other"
    s3.list_objects_v2 = real_list


# ---- ignored events ---------------------------------------------------------------------------


@pytest.mark.parametrize("evt, why", [
    (event(1, endpoint="someone-elses-endpoint"), "ignored: other endpoint"),
    (event(1, status="UPDATING"), "ignored: not InService"),
    (event(1, status="FAILED"), "ignored: not InService"),
    ({}, "ignored: other endpoint"),
])
def test_other_events_are_ignored_without_aws_calls(env, caplog, evt, why):
    caplog.set_level(logging.INFO)
    s3, sm = FakeS3(), FakeSageMaker()
    assert L.handler(evt, s3=s3, sm=sm) == {"action": "ignored"}
    assert sm.calls == [] and s3.puts == []
    assert decisions(caplog)[-1] == why


def test_endpoint_no_longer_in_service_is_ignored(env, caplog):
    caplog.set_level(logging.INFO)
    s3 = FakeS3()
    put_run(s3, 2)
    assert L.handler(event(1), s3=s3, sm=FakeSageMaker(version=2, status="Updating")) == {"action": "ignored"}
    assert s3.puts == [] and decisions(caplog)[-1] == "ignored: endpoint is no longer InService"


def test_deleted_endpoint_is_ignored(env):
    s3 = FakeS3()
    assert L.handler(event(1), s3=s3, sm=FakeSageMaker(exists=False)) == {"action": "ignored"}
    assert s3.puts == []


# ---- wrong or missing version: raise (-> retries, error alarm) ------------------------------


@pytest.mark.parametrize("sm, message", [
    (FakeSageMaker(version=2, package_version=1), "expected version 2"),
    (FakeSageMaker(version=1, package_group="someone-elses-group"), "expected version 1 of"),
    (FakeSageMaker(version=1, model_name="hand-made-model"), "not named"),
    (FakeSageMaker(version=1, model_name=f"other-endpoint-v1"), "not named"),
    (FakeSageMaker(version=1, model_data="s3://elsewhere/pipeline/x/exec/models/model.tar.gz"), "is not under"),
    (FakeSageMaker(version=1, model_data=f"s3://{BUCKET}/manual/model.tar.gz"), "is not under"),
])
def test_wrong_version_raises_and_writes_nothing(env, sm, message):
    s3 = FakeS3()
    put_run(s3, 1), put_run(s3, 2)
    with pytest.raises(B.BaselineError, match=message):
        L.handler(event(sm.version), s3=s3, sm=sm)
    assert s3.puts == []


def test_missing_training_features_raise(env):
    s3, sm = FakeS3(), FakeSageMaker(version=3)  # version 3's run has no features
    with pytest.raises(B.BaselineError, match="training features are missing"):
        L.handler(event(3), s3=s3, sm=sm)
    assert s3.puts == []


def test_write_failure_raises(env):
    s3, sm = FakeS3(), FakeSageMaker(version=1)
    put_run(s3, 1)
    s3.fail_put = ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "PutObject")
    with pytest.raises(ClientError):
        L.handler(event(1), s3=s3, sm=sm)


# ---- manual fallback script: same code ------------------------------------------------------


@pytest.fixture
def script_aws(monkeypatch):
    s3, sm = FakeS3(), FakeSageMaker(version=1)

    class Session:
        def __init__(self, **_):
            pass

        def client(self, name):
            return {"s3": s3, "sagemaker": sm}[name]

    monkeypatch.setattr(S.boto3, "Session", Session)
    args = ["--endpoint", EP, "--model-package-group", GROUP, "--artifacts-bucket", BUCKET, "--region", "us-east-1"]
    return s3, sm, args


def test_script_builds_skips_and_force_rebuilds(script_aws, capsys):
    s3, sm, args = script_aws
    rows = put_run(s3, 1)
    key = "monitoring/baseline/v1/baseline.json"

    assert S.main(args) == 0
    assert f"Baseline: {len(rows):,} rows" in capsys.readouterr().out
    first = s3.objects[key]

    assert S.main(args) == 0
    assert "nothing to do: baseline exists" in capsys.readouterr().out
    assert s3.objects[key] == first

    s3.objects[key] = b"stale"
    assert S.main(args + ["--force"]) == 0
    assert s3.puts[-1] == {"Key": key, "IfNoneMatch": None}  # --force overwrites
    assert json.loads(s3.objects[key])["rows"] == len(rows)


def test_script_refuses_when_not_in_service_or_wrong_version(script_aws):
    s3, sm, args = script_aws
    sm.status = "Updating"
    with pytest.raises(SystemExit, match="is Updating"):
        S.main(args)
    sm.status, sm.package_version = "InService", 7
    with pytest.raises(SystemExit, match="expected version 1"):
        S.main(args)
    assert s3.puts == []


# ---- IAM: scoped as documented ------------------------------------------------------------


def policy_block():
    text = (ROOT / "terraform/modules/iam/main.tf").read_text()
    start = text.index('data "aws_iam_policy_document" "baseline_lambda" {')
    return text[start:text.index('resource "aws_iam_role_policy" "baseline_lambda"')]


def test_baseline_role_reads_features_and_writes_only_baselines():
    block = policy_block()
    action_lists = re.findall(r"actions\s*=\s*\[([^\]]*)\]", block)
    actions = {a for listed in action_lists for a in re.findall(r'"([a-z0-9]+:[A-Za-z]+)"', listed)}
    assert actions == {
        "sagemaker:DescribeEndpoint", "sagemaker:DescribeEndpointConfig", "sagemaker:DescribeModel",
        "sagemaker:DescribeModelPackage", "s3:GetObject", "s3:ListBucket", "s3:PutObject",
        "logs:CreateLogStream", "logs:PutLogEvents",
    }
    write = block[block.index('sid       = "WriteBaseline"'):]
    assert re.search(r'resources = \["\$\{var.artifacts_bucket_arn\}/monitoring/baseline/v\*/baseline.json"\]', write)
    read = block[block.index('sid     = "ReadTrainingFeatures"'):block.index('sid       = "ListBaselines"')]
    assert re.findall(r'/pipeline/\$\{var.pipeline_name\}/\*/features/(\w+)/\1.csv', read) == ["train", "validation"]


def test_drift_check_points_to_the_automatic_build(monkeypatch):
    for k, v in {"ENDPOINT_NAME": EP, "ARTIFACTS_BUCKET": BUCKET, "METRIC_NAMESPACE": "ns"}.items():
        monkeypatch.setenv(k, v)

    class CW:
        def put_metric_data(self, **_):
            pass

    report = drift_lambda.handler({}, s3=FakeS3(), sm=FakeSageMaker(version=4), cloudwatch=CW())
    assert report["status"] == "skipped"
    assert "no baseline for version 4" in report["reason"] and "baseline Lambda" in report["reason"]
    assert "setup_drift_baseline.py" in report["reason"]
