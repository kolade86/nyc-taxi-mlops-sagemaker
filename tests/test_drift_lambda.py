"""The drift Lambda (src/monitoring/drift_lambda.py) on sample capture files.

In-memory fakes stand in for S3, SageMaker and CloudWatch. Capture files are
written in SageMaker's data capture format, from feature rows built with the
pipeline's features.py on synthetic processed months: September drawn like
August (no drift), January with busier zones (drift in the demand features).
"""

import base64
import io
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

import drift_analysis as DA
import drift_lambda as L
import send_traffic as T
import setup_drift_baseline as B
from month_features import F, ProcessedData, month_features, training_features

EP = "nyc-taxi-mlops-dev-zone-demand"
BUCKET = "artifacts"
NS = "nyc-taxi-mlops/drift"
END = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)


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
        assert name == "list_objects_v2"
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]} if keys else {}

        return Paginator()


class FakeSageMaker:
    def __init__(self, version=1, exists=True):
        self.version, self.exists = version, exists

    def describe_endpoint(self, EndpointName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": f'Could not find endpoint "{EndpointName}".'}}, "DescribeEndpoint")
        return {"EndpointConfigName": f"{EP}-v{self.version}-20261129-101500", "EndpointStatus": "InService"}

    def describe_endpoint_config(self, EndpointConfigName):
        return {"ProductionVariants": [{"ModelName": f"{EP}-v{self.version}"}]}


class FakeCloudWatch:
    def __init__(self):
        self.calls = []

    def put_metric_data(self, Namespace, MetricData):
        self.calls.append((Namespace, MetricData))


# ---- data -------------------------------------------------------------------------------


def write_month(root, year, month, busy=1.0):
    """20 zones from very quiet to busy, with a daily rhythm, like the real data.

    (With only a few flat zones the 7-day mean is pure noise and so strongly
    autocorrelated that two months of the *same* demand differ by chance.)
    """
    rng = np.random.default_rng(month)
    hours = F.month_hours(year, month)
    rhythm = 1 + 0.8 * np.sin((hours.hour.to_numpy() - 9) / 24 * 2 * np.pi)
    frames = [pd.DataFrame({"zone_id": z, "pickup_hour": hours,
                            "trips": rng.poisson(0.2 * 1.35 ** z * rhythm * busy)})
              for z in range(1, 21)]
    path = root / f"year={year}" / f"month={month}"
    path.mkdir(parents=True)
    pd.concat(frames).to_parquet(path / "part-00000.parquet", index=False)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("processed")
    write_month(root, 2026, 8)
    write_month(root, 2026, 9)            # same demand as August
    write_month(root, 2026, 1, busy=3.0)  # winter, exaggerated so all demand features flag
    source = ProcessedData(local_dir=str(root))
    train = training_features("2026-08", "2026-09", source)
    return {
        "train": train,
        "sep": month_features("2026-09", source),
        "jan": month_features("2026-01", source),
        "baseline": B.build_baseline(train[F.FEATURES], 1, f"{EP}-v1", "s3://test/run"),
    }


def capture_record(lines, at, base64_encoded=False):
    text = "\n".join(lines)
    data = base64.b64encode(text.encode()).decode() if base64_encoded else text
    return json.dumps({
        "captureData": {
            "endpointInput": {"observedContentType": "text/csv", "mode": "INPUT", "data": data,
                              "encoding": "BASE64" if base64_encoded else "CSV"},
            "endpointOutput": {"observedContentType": "text/csv", "mode": "OUTPUT", "data": "1.0", "encoding": "CSV"},
        },
        "eventMetadata": {"eventId": "x", "inferenceTime": at.strftime("%Y-%m-%dT%H:%M:%SZ")},
        "eventVersion": "0",
    })


def add_captures(s3, lines, start, per_file=50, rows_per_request=1, base64_encoded=False):
    """Spread requests over the hour after start, in hourly capture folders."""
    requests = [lines[i:i + rows_per_request] for i in range(0, len(lines), rows_per_request)]
    for f in range(0, len(requests), per_file):
        batch = requests[f:f + per_file]
        at = start + timedelta(seconds=int(3599 * f / max(len(requests), 1)))
        key = f"datacapture/{EP}/AllTraffic/{at:%Y/%m/%d/%H}/{at:%M-%S}-{f:05d}.jsonl"
        s3.put_object(Bucket=BUCKET, Key=key, Body="\n".join(capture_record(r, at, base64_encoded) for r in batch))


@pytest.fixture
def env(monkeypatch):
    for k, v in {"ENDPOINT_NAME": EP, "ARTIFACTS_BUCKET": BUCKET, "METRIC_NAMESPACE": NS,
                 "MIN_ROWS": "500", "DRIFT_THRESHOLD": "0.1"}.items():
        monkeypatch.setenv(k, v)


def setup(data, rows, rows_per_request=1, base64_encoded=False, version=1):
    s3, cw = FakeS3(), FakeCloudWatch()
    s3.put_object(Bucket=BUCKET, Key="monitoring/baseline/v1/baseline.json", Body=json.dumps(data["baseline"]))
    add_captures(s3, T.payload_lines(rows), END - timedelta(hours=1), rows_per_request=rows_per_request,
                 base64_encoded=base64_encoded)
    return s3, FakeSageMaker(version), cw


def run(s3, sm, cw, **event):
    return L.handler(event, s3=s3, sm=sm, cloudwatch=cw, now=END)


# ---- tests ------------------------------------------------------------------------------


def test_september_like_traffic_shows_no_drift(env, data):
    rows = T.select_rows(data["sep"], 1000, seed=1)
    report = run(*setup(data, rows))
    assert report["status"] == "ok" and report["violations"] == []
    assert report["rows"] == 1000 and report["requests"] == 1000
    assert report["max_feature_drift"] < 0.1


def test_january_like_traffic_flags_the_demand_features(env, data):
    rows = T.select_rows(data["jan"], 2000, seed=2)
    report = run(*setup(data, rows))
    assert report["status"] == "drift"
    assert {"rolling_mean_7d", "lag_24h", "lag_168h"} <= set(report["violations"])
    assert not {"hour_of_day", "PULocationID"} & set(report["violations"])


def test_distances_match_drift_analysis(env, data):
    """Same rows, same numbers: the Lambda and drift_analysis.py share drift.py."""
    rows = T.select_rows(data["jan"], 2000, seed=3)
    report = run(*setup(data, rows))
    expected = DA.compare(data["train"], rows, sample_sizes=())
    for got, want in zip(report["features"], expected.itertuples()):
        assert got["feature"] == want.feature
        assert got["linf"] == pytest.approx(want.linf, abs=1e-12)
        assert got["robust"] == pytest.approx(want.robust_all, abs=1e-12)


def test_too_few_rows_are_skipped(env, data):
    s3, sm, cw = setup(data, T.select_rows(data["jan"], 120, seed=4))
    report = run(s3, sm, cw)
    assert report["status"] == "skipped" and "120 rows" in report["reason"]
    namespace, metrics = cw.calls[-1]
    assert [m["MetricName"] for m in metrics] == ["RowsAnalysed"]  # no drift value -> alarm stays quiet
    assert report["report"].endswith("-skipped.json")


def test_metric_payloads(env, data):
    s3, sm, cw = setup(data, T.select_rows(data["jan"], 1000, seed=5))
    report = run(s3, sm, cw)
    namespace, metrics = cw.calls[-1]
    assert namespace == NS
    by_name = {}
    for m in metrics:
        by_name.setdefault(m["MetricName"], []).append(m)
    assert by_name["RowsAnalysed"][0]["Value"] == 1000.0
    assert by_name["RowsAnalysed"][0]["Dimensions"] == [{"Name": "EndpointName", "Value": EP}]
    features = {d["Value"] for m in by_name["FeatureDrift"] for d in m["Dimensions"] if d["Name"] == "Feature"}
    assert features == set(F.FEATURES)
    assert all({"Name": "EndpointName", "Value": EP} in m["Dimensions"] for m in by_name["FeatureDrift"])
    (max_drift,) = by_name["MaxFeatureDrift"]
    assert max_drift["Dimensions"] == [{"Name": "EndpointName", "Value": EP}]  # what the alarm watches
    assert max_drift["Value"] == pytest.approx(report["max_feature_drift"])
    assert all(m["Timestamp"] == END for m in metrics)


def test_report_written_to_s3(env, data):
    s3, sm, cw = setup(data, T.select_rows(data["sep"], 600, seed=6))
    report = run(s3, sm, cw)
    key = report["report"].removeprefix(f"s3://{BUCKET}/")
    assert key.startswith("monitoring/reports/2026/11/29/20261129T180000Z-")
    saved = json.loads(s3.objects[key])
    assert saved["status"] == report["status"] and len(saved["features"]) == 7
    assert saved["baseline"] == f"s3://{BUCKET}/monitoring/baseline/v1/baseline.json"


def test_only_requests_inside_the_window_count(env, data):
    s3, sm, cw = setup(data, T.select_rows(data["sep"], 600, seed=7))
    add_captures(s3, T.payload_lines(T.select_rows(data["jan"], 900, seed=8)), END)  # the hour after the window
    report = run(s3, sm, cw)
    assert report["rows"] == 600 and report["status"] == "ok"
    later = run(s3, sm, cw, start="2026-11-29T18:00:00Z", end="2026-11-29T19:00:00Z")
    assert later["rows"] == 900 and later["status"] == "drift"


def test_multi_row_and_base64_requests_and_malformed_rows(env, data):
    rows = T.select_rows(data["sep"], 600, seed=9)
    s3, sm, cw = setup(data, rows, rows_per_request=20, base64_encoded=True)
    add_captures(s3, ["not,a,number,row,x,y,z", "1,2,3"], END - timedelta(minutes=30))
    report = run(s3, sm, cw)
    assert report["rows"] == 600 and report["requests"] == 30 + 2 and report["malformed_rows"] == 2


def test_no_baseline_for_the_deployed_version_is_skipped(env, data):
    s3, _, cw = setup(data, T.select_rows(data["sep"], 600, seed=10))
    report = run(s3, FakeSageMaker(version=2), cw)
    assert report["status"] == "skipped" and "no baseline for version 2" in report["reason"]


def test_no_endpoint_is_skipped(env, data):
    report = run(FakeS3(), FakeSageMaker(exists=False), FakeCloudWatch())
    assert report["status"] == "skipped" and "does not exist" in report["reason"]


def test_min_rows_override_and_window_hours(env, data):
    s3, sm, cw = setup(data, T.select_rows(data["jan"], 200, seed=11))
    assert run(s3, sm, cw)["status"] == "skipped"
    report = run(s3, sm, cw, min_rows=100, hours=2)
    assert report["status"] in ("ok", "drift") and report["rows"] == 200
    assert report["window"]["start"].startswith("2026-11-29T16:00")


def test_hour_prefixes_cover_the_window():
    start = datetime(2026, 11, 29, 16, 30, tzinfo=timezone.utc)
    assert L.hour_prefixes("d/", start, start + timedelta(hours=1)) == ["d/2026/11/29/16/", "d/2026/11/29/17/"]


def test_run_drift_check_describes_reports(env, data):
    import run_drift_check as R

    drift_report = run(*setup(data, T.select_rows(data["jan"], 2000, seed=12)))
    text = "\n".join(R.describe(drift_report))
    assert "2,000 rows from 2,000 requests" in text
    assert "rolling_mean_7d  distance" in text and "DRIFT" in text
    assert "RESULT: drift on" in text and "alarm" in text

    skipped = run(*setup(data, T.select_rows(data["sep"], 50, seed=13)))
    assert "SKIPPED: 50 rows in the window, fewer than 500" in "\n".join(R.describe(skipped))


def test_metrics_are_stamped_with_the_check_time_not_the_window(env, data):
    """An on-demand check of an earlier window must publish 'now', so the
    5-minute alarm evaluates it straight away (a backdated point never would)."""
    rows = T.select_rows(data["jan"], 1000, seed=14)
    s3, sm, cw = setup(data, rows)  # traffic in the hour before END
    checked = END + timedelta(minutes=8, seconds=26)  # the check runs later
    report = L.handler({"start": "2026-11-29T17:00:00Z", "end": "2026-11-29T18:00:00Z"},
                       s3=s3, sm=sm, cloudwatch=cw, now=checked)
    _, metrics = cw.calls[-1]
    assert {m["MetricName"] for m in metrics} == {"RowsAnalysed", "FeatureDrift", "MaxFeatureDrift"}
    assert all(m["Timestamp"] == checked for m in metrics)
    assert all(m["Timestamp"] != END for m in metrics)  # not the window end
    # the analysed window stays in the report (and its key)
    assert report["window"] == {"start": "2026-11-29T17:00:00+00:00", "end": "2026-11-29T18:00:00+00:00"}
    assert report["checked_at"] == checked.isoformat()
    assert report["report"].endswith("20261129T180000Z-drift.json")
