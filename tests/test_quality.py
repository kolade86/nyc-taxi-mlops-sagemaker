"""Model-quality monitoring: inference IDs, ground truth, the join, the
metrics (the pipeline's own evaluate.py functions), the threshold, and the
quality Lambda end to end on in-memory fakes of S3, SageMaker and CloudWatch.
"""

import io
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

import build_ground_truth as BG
import capture
import evaluate as E
import ground_truth as G
import invoke_endpoint as IE
import quality as Q
import quality_lambda as QL
import run_quality_check as R
import send_traffic as T
from month_features import F, ProcessedData, month_features

ROOT = Path(__file__).resolve().parent.parent
EP = "nyc-taxi-mlops-dev-zone-demand"
BUCKET = "artifacts"
NS = "nyc-taxi-mlops/quality"
RUN = f"s3://{BUCKET}/pipeline/{EP}/exec-2"
EVAL_MAE = 4.0
NOW = datetime(2026, 12, 5, 16, 10, tzinfo=timezone.utc)
WINDOW = {"start": "2026-12-05T15:00:00Z", "end": "2026-12-05T16:00:00Z"}


# ---- fakes ------------------------------------------------------------------------------


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, **_):
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]} if keys else {}

        return Paginator()


class FakeSageMaker:
    def __init__(self, version=2, exists=True, package_version=None, evaluation=f"{RUN}/evaluation/evaluation.json"):
        self.version, self.exists = version, exists
        self.package_version = package_version or version
        self.evaluation = evaluation

    def describe_endpoint(self, EndpointName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": f'Could not find endpoint "{EndpointName}".'}}, "DescribeEndpoint")
        return {"EndpointConfigName": f"{EP}-v{self.version}-x", "EndpointStatus": "InService"}

    def describe_endpoint_config(self, EndpointConfigName):
        return {"ProductionVariants": [{"ModelName": f"{EP}-v{self.version}"}]}

    def describe_model(self, ModelName):
        return {"Containers": [{"ModelPackageName": f"arn:aws:sagemaker:us-east-1:0:model-package/{EP}/{self.package_version}"}]}

    def describe_model_package(self, ModelPackageName):
        package = {"ModelPackageGroupName": EP, "ModelPackageVersion": self.package_version,
                   "InferenceSpecification": {"Containers": [{"ModelDataUrl": f"{RUN}/models/m/model.tar.gz"}]}}
        if self.evaluation:
            package["ModelMetrics"] = {"ModelQuality": {"Statistics": {"S3Uri": self.evaluation}}}
        return package


class FakeCloudWatch:
    def __init__(self):
        self.calls = []

    def put_metric_data(self, Namespace, MetricData):
        self.calls.append((Namespace, MetricData))


# ---- data -------------------------------------------------------------------------------

SEP = datetime(2026, 9, 1)


def sep_truth(zones=(1, 2, 3), hours=720) -> dict:
    """Synthetic September: trips = zone * 10 + hour of day."""
    counts = {z: [z * 10 + (h % 24) for h in range(hours)] for z in zones}
    return G.build_doc("2026-09", SEP, hours, counts, "test", "now")


def record(rid, prediction, at, rows=1, output=None):
    data = "\n".join(["1,2,0,161,5.0,6.0,7.5"] * rows) + "\n"
    meta = {"eventId": "e", "inferenceTime": at.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if rid is not None:
        meta["inferenceId"] = rid
    return {"captureData": {"endpointInput": {"data": data, "encoding": "CSV"},
                            "endpointOutput": {"data": output if output is not None else f"{prediction}\n", "encoding": "CSV"}},
            "eventMetadata": meta, "eventVersion": "0"}


def add_records(s3, records):
    by_hour = {}
    for r in records:
        at = capture.parse_time(r["eventMetadata"]["inferenceTime"])
        by_hour.setdefault(f"datacapture/{EP}/AllTraffic/{at:%Y/%m/%d/%H}/f.jsonl", []).append(json.dumps(r))
    for key, lines in by_hour.items():
        s3.objects[key] = ("\n".join(lines) + "\n").encode()


def zone_hours(n, zones=(1, 2, 3)):
    """n distinct (zone, hour) cells of synthetic September."""
    return [(zones[i % len(zones)], SEP + timedelta(hours=i // len(zones))) for i in range(n)]


def setup(n=2000, error=3.0, truth=True, start=datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)):
    """n requests in the window, each off by `error` trips (so MAE = error)."""
    s3, doc = FakeS3(), sep_truth()
    s3.objects[f"pipeline/{EP}/exec-2/evaluation/evaluation.json"] = json.dumps(
        {"regression_metrics": {"mae": {"value": EVAL_MAE}}}).encode()
    if truth:
        s3.objects["monitoring/ground_truth/2026-09.json"] = json.dumps(doc).encode()
    gt = G.GroundTruth(doc)
    recs = [record(G.inference_id(z, h), gt.actual(z, h) + (error if i % 2 else -error),
                   start + timedelta(seconds=i))
            for i, (z, h) in enumerate(zone_hours(n))]
    add_records(s3, recs)
    return s3


@pytest.fixture
def env(monkeypatch):
    for k, v in {"ENDPOINT_NAME": EP, "MODEL_PACKAGE_GROUP": EP, "ARTIFACTS_BUCKET": BUCKET,
                 "METRIC_NAMESPACE": NS, "MIN_MATCHED_ROWS": "2000", "MAE_RATIO_THRESHOLD": "1.25",
                 "GROUND_TRUTH_DELAY_HOURS": "0"}.items():
        monkeypatch.setenv(k, v)


def run(s3, sm=None, cw=None, event=None, now=NOW):
    return QL.handler(dict(WINDOW) if event is None else event, s3=s3, sm=sm or FakeSageMaker(),
                      cloudwatch=cw or FakeCloudWatch(), now=now)


# ---- inference IDs ----------------------------------------------------------------------


def test_inference_id_round_trip_and_limits():
    rid = G.inference_id(161, datetime(2026, 9, 15, 7))
    assert rid == "161|2026-09-15T07:00:00" and len(rid) <= 64
    assert re.fullmatch(r"\S[\x20-\x7e]*", rid)  # InvokeEndpoint: \A\S[\p{Print}]*\z
    assert G.parse_inference_id(rid) == (161, datetime(2026, 9, 15, 7))


@pytest.mark.parametrize("bad", [None, "", "161", "x|2026-09-15T07:00:00", "161|2026-09-15 07:00",
                                 "161|2026-09-15T07:30:00", "1|2|3"])
def test_bad_inference_ids_are_rejected(bad):
    with pytest.raises(G.BadInferenceId):
        G.parse_inference_id(bad)


def test_traffic_scripts_send_the_same_id_format():
    rows = pd.DataFrame({"PULocationID": [161, 4], "pickup_hour": pd.to_datetime(["2026-09-15 07:00", "2026-01-31 23:00"])})
    assert T.inference_ids(rows) == ["161|2026-09-15T07:00:00", "4|2026-01-31T23:00:00"]
    # invoke_endpoint reads pickup_hour as text from test_with_header/test.csv
    assert IE.row_ids(rows.assign(pickup_hour=["2026-09-15 07:00:00", "2026-01-31 23:00:00"])) == T.inference_ids(rows)


# ---- ground truth -----------------------------------------------------------------------


def test_ground_truth_lookup():
    gt = G.GroundTruth(sep_truth())
    assert gt.actual(2, datetime(2026, 9, 1, 5)) == 25
    assert gt.actual(3, datetime(2026, 9, 30, 23)) == 53          # last hour of the month
    assert gt.actual(3, datetime(2026, 10, 1, 0)) is None         # next month
    assert gt.actual(3, datetime(2026, 8, 31, 23)) is None        # previous month
    assert gt.actual(99, datetime(2026, 9, 1, 5)) is None         # zone not in the data
    assert gt.actual(2, datetime(2026, 9, 1, 5, 30)) is None      # not on the hour


def test_build_doc_rejects_short_rows():
    with pytest.raises(ValueError, match="zone 1: 3 hours, expected 4"):
        G.build_doc("2026-09", SEP, 4, {1: [0, 1, 2]}, "s", "b")


def write_month(root, year, month, zones=range(1, 6), skip_zone=None):
    rng = np.random.default_rng(month)
    hours = F.month_hours(year, month)
    frames = [pd.DataFrame({"zone_id": z, "pickup_hour": hours, "trips": rng.poisson(3 * z, len(hours))})
              for z in zones if z != skip_zone]
    df = pd.concat(frames)
    df = df[df["trips"] > 0]  # like Glue: only zone-hours with trips... then zero-filled
    path = root / f"year={year}" / f"month={month}"
    path.mkdir(parents=True)
    df.to_parquet(path / "part-00000.parquet", index=False)


def test_ground_truth_matches_the_features_trips(tmp_path):
    """Every row send_traffic can send finds its actual trips, equal to the
    label the features carry (zone 5 has no trips in September at all)."""
    write_month(tmp_path, 2026, 8)
    write_month(tmp_path, 2026, 9, skip_zone=5)
    write_month(tmp_path, 2026, 1)
    source = ProcessedData(local_dir=str(tmp_path))
    docs = {d["month"]: d for d in BG.build(source, ["2026-08", "2026-09", "2026-01"], ["2026-09", "2026-01"], "test")}
    assert set(docs) == {"2026-09", "2026-01"} and docs["2026-09"]["hours"] == 720 and docs["2026-01"]["hours"] == 744
    for month in ("2026-09", "2026-01"):
        gt = G.GroundTruth(docs[month])
        rows = month_features(month, source)
        for zone, hour, trips in zip(rows["PULocationID"], rows["pickup_hour"], rows["trips"]):
            assert gt.actual(zone, hour.to_pydatetime()) == trips
    assert set(docs["2026-09"]["zones"]["5"]) == {0}


# ---- capture parsing and the join ---------------------------------------------------------


def test_response_values_and_inference_id():
    at = datetime(2026, 12, 5, 15, tzinfo=timezone.utc)
    assert capture.response_values(record("a", 0, at, output="1.5,2.5")) == [1.5, 2.5]
    assert capture.response_values(record("a", 0, at, output="1.5\n2.5\n")) == [1.5, 2.5]
    assert capture.inference_id(record("161|2026-09-01T00:00:00", 1, at)) == "161|2026-09-01T00:00:00"
    assert capture.inference_id(record(None, 1, at)) is None


def test_predictions_keep_only_joinable_requests():
    at = datetime(2026, 12, 5, 15, tzinfo=timezone.utc)
    recs = [record("1|2026-09-01T00:00:00", 3.0, at), record(None, 3.0, at),
            record("1|2026-09-01T01:00:00", 3.0, at, rows=2, output="1\n2"), record("1|2026-09-01T02:00:00", 0, at, output="oops")]
    preds, counts = Q.predictions(recs)
    assert [p["id"] for p in preds] == ["1|2026-09-01T00:00:00"]
    assert counts == {"requests": 4, "without_id": 1, "unusable": 2}


def test_join_matched_unmatched_duplicates_and_bad_ids():
    gt = G.GroundTruth(sep_truth())
    preds = [
        {"id": "1|2026-09-01T05:00:00", "time": "2026-12-05T15:00:00Z", "predicted": 99.0},
        {"id": "1|2026-09-01T05:00:00", "time": "2026-12-05T15:00:09Z", "predicted": 14.0},  # later: kept
        {"id": "1|2026-09-01T05:00:00", "time": "2026-12-05T15:00:01Z", "predicted": 50.0},
        {"id": "2|2026-09-02T00:00:00", "time": "2026-12-05T15:00:02Z", "predicted": 21.0},
        {"id": "7|2026-09-02T00:00:00", "time": "2026-12-05T15:00:03Z", "predicted": 1.0},   # zone not in truth
        {"id": "3|2026-01-10T08:00:00", "time": "2026-12-05T15:00:04Z", "predicted": 1.0},   # January: no file
        {"id": "garbage", "time": "2026-12-05T15:00:05Z", "predicted": 1.0},
    ]
    matched, counts = Q.join(preds, lambda month: gt if month == "2026-09" else None)
    assert [(m["id"], m["actual"], m["predicted"]) for m in matched] == [
        ("1|2026-09-01T05:00:00", 15, 14.0), ("2|2026-09-02T00:00:00", 20, 21.0)]
    assert counts == {"duplicates": 2, "bad_id": 1, "no_ground_truth": 2, "missing_months": ["2026-01"]}


# ---- metrics and threshold -------------------------------------------------------------------


def test_scores_are_the_pipelines_metrics():
    rng = np.random.default_rng(0)
    actual = rng.poisson(20, 3000)
    predicted = np.clip(actual + rng.normal(0, 5, 3000), 0, None)
    matched = [{"actual": int(a), "predicted": float(p)} for a, p in zip(actual, predicted)]
    scores = Q.score(matched, evaluation_mae=4.0)
    assert scores["mae"] == E.mae(actual, predicted) and scores["rmse"] == E.rmse(actual, predicted)
    assert scores["wape"] == E.wape(actual, predicted)
    # and those are what they claim to be
    assert scores["mae"] == pytest.approx(np.mean(np.abs(actual - predicted)))
    assert scores["wape"] == pytest.approx(np.abs(actual - predicted).sum() / actual.sum())
    assert scores["mae_vs_evaluation"] == pytest.approx(scores["mae"] / 4.0)


def test_wape_is_none_without_trips():
    assert Q.score([{"actual": 0, "predicted": 1.0}] * 3, 4.0)["wape"] is None


@pytest.mark.parametrize("ratio, expected", [(0.97, False), (1.2, False), (1.25, False), (1.2501, True), (1.6, True)])
def test_threshold_decision(ratio, expected):
    assert Q.degraded(ratio, 1.25) is expected


def test_defaults_are_the_measured_values():
    assert Q.MIN_MATCHED_ROWS == 2000 and Q.MAE_RATIO_THRESHOLD == 1.25


# ---- the Lambda -------------------------------------------------------------------------------


def test_ok_window_publishes_metrics_and_a_report(env):
    s3, cw = setup(n=2000, error=3.0), FakeCloudWatch()
    report = run(s3, cw=cw)
    assert report["status"] == "ok" and report["version"] == 2
    assert report["matched_rows"] == 2000 and report["requests"] == 2000
    assert report["mae"] == pytest.approx(3.0) and report["mae_vs_evaluation"] == pytest.approx(0.75)
    assert report["evaluation_mae"] == EVAL_MAE and report["evaluation"] == f"{RUN}/evaluation/evaluation.json"

    namespace, metrics = cw.calls[-1]
    assert namespace == NS
    names = {(m["MetricName"], tuple(d["Name"] for d in m["Dimensions"])) for m in metrics}
    for name in ("ModelMAE", "ModelWAPE", "MatchedRows", "MAEvsEvaluation"):
        assert (name, ("EndpointName",)) in names                    # the alarm's series
        assert (name, ("EndpointName", "ModelVersion")) in names     # per version
    assert all(m["Timestamp"] == NOW for m in metrics)                # check time, not window
    version_dims = [m["Dimensions"] for m in metrics if len(m["Dimensions"]) == 2]
    assert all(d[1] == {"Name": "ModelVersion", "Value": "2"} for d in version_dims)

    key = report["report"].removeprefix(f"s3://{BUCKET}/")
    assert key == "monitoring/quality/2026/12/05/20261205T160000Z-ok.json"
    assert json.loads(s3.objects[key])["mae_vs_evaluation"] == pytest.approx(0.75)


def test_degraded_window(env):
    report = run(setup(n=2100, error=5.5))  # MAE 5.5 vs 4.0 at evaluation
    assert report["status"] == "degraded" and report["mae_vs_evaluation"] == pytest.approx(1.375)
    assert report["report"].endswith("-degraded.json")


def test_too_few_matched_rows_are_skipped(env):
    cw = FakeCloudWatch()
    report = run(setup(n=1500), cw=cw)
    assert report["status"] == "skipped" and "1500 matched rows in the window, fewer than 2000" in report["reason"]
    _, metrics = cw.calls[-1]
    assert {m["MetricName"] for m in metrics} == {"MatchedRows"}      # no ratio -> alarm stays quiet
    assert run(setup(n=1500), event={**WINDOW, "min_rows": 1000})["status"] == "ok"  # override


def test_missing_ground_truth_is_skipped_with_the_fix(env):
    report = run(setup(n=2000, truth=False))
    assert report["status"] == "skipped" and report["matched_rows"] == 0
    assert report["missing_months"] == ["2026-09"] and report["no_ground_truth"] == 2000
    assert "no ground truth for 2026-09" in report["reason"] and "build_ground_truth.py" in report["reason"]


def test_requests_without_ids_are_counted(env):
    s3 = setup(n=10)
    add_records(s3, [record(None, 1.0, datetime(2026, 12, 5, 15, 30, tzinfo=timezone.utc))])
    report = run(s3)
    assert report["without_id"] >= 1 and "without an inference ID" in report["reason"]


def test_only_requests_inside_the_window_count(env):
    s3 = setup(n=2000)
    later = setup(n=300, start=datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc))  # next hour
    s3.objects.update({k: v for k, v in later.objects.items() if k.startswith("datacapture/")})
    assert run(s3)["matched_rows"] == 2000


def test_delay_shifts_the_scheduled_window(env, monkeypatch):
    monkeypatch.setenv("GROUND_TRUTH_DELAY_HOURS", "48")
    report = run(setup(n=10), event={})
    assert report["window"] == {"start": "2026-12-03T15:10:00+00:00", "end": "2026-12-03T16:10:00+00:00"}
    assert report["delay_hours"] == 48


def test_no_endpoint_is_skipped(env):
    report = run(FakeS3(), sm=FakeSageMaker(exists=False))
    assert report["status"] == "skipped" and "does not exist" in report["reason"]


def test_wrong_version_raises(env):
    with pytest.raises(QL.QualityError, match="can't tell which version"):
        run(setup(n=10), sm=FakeSageMaker(version=2, package_version=1))


@pytest.mark.parametrize("evaluation", [None, "s3://elsewhere/evaluation.json"])
def test_missing_evaluation_raises(env, evaluation):
    with pytest.raises(QL.QualityError, match="no evaluation.json"):
        run(setup(n=10), sm=FakeSageMaker(evaluation=evaluation))


# ---- on-demand script ---------------------------------------------------------------------


def test_run_quality_check_describes_reports(env):
    ok = "\n".join(R.describe(run(setup(n=2000, error=3.0))))
    assert "2,000 requests, 2,000 matched with actual trips" in ok
    assert "MAE  3.000 trips per zone-hour (at evaluation: 4.000)" in ok
    assert "RESULT: ok, MAE 0.750x evaluation (25.0% better than at evaluation), threshold 1.25" in ok

    bad = "\n".join(R.describe(run(setup(n=2000, error=6.0))))
    assert "RESULT: DEGRADED, MAE 1.500x evaluation (50.0% worse than at evaluation), above 1.25" in bad

    skipped = "\n".join(R.describe(run(setup(n=100))))
    assert "SKIPPED: 100 matched rows in the window, fewer than 2000" in skipped


# ---- IAM: scoped as documented ----------------------------------------------------------------


def test_quality_role_reads_inputs_and_writes_only_its_reports():
    text = (ROOT / "terraform/modules/iam/main.tf").read_text()
    block = text[text.index('data "aws_iam_policy_document" "quality_lambda" {'):text.index('resource "aws_iam_role_policy" "quality_lambda"')]
    actions = {a for listed in re.findall(r"actions\s*=\s*\[([^\]]*)\]", block)
               for a in re.findall(r'"([a-z0-9]+:[A-Za-z]+)"', listed)}
    assert actions == {
        "sagemaker:DescribeEndpoint", "sagemaker:DescribeEndpointConfig", "sagemaker:DescribeModel",
        "sagemaker:DescribeModelPackage", "s3:ListBucket", "s3:GetObject", "s3:PutObject",
        "cloudwatch:PutMetricData", "logs:CreateLogStream", "logs:PutLogEvents",
    }
    write = block[block.index('sid       = "WriteReports"'):]
    assert re.search(r'resources = \["\$\{var.artifacts_bucket_arn\}/monitoring/quality/\*"\]', write)
    assert 'values   = [var.quality_metric_namespace]' in block
