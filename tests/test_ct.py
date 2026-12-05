"""Continuous training: the month rule (src/ct/months.py), the router Lambda
(src/ct/ct_router.py), the Step Functions definition, multi-month training
windows in features.py, and the script changes (run_pipeline.py months and
running-execution guard, ingest_data.py --hold-back, release_month.py).
In-memory fakes; no AWS.
"""

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from botocore.exceptions import ClientError

import ct_router as R
import features as F
import ingest_data as I
import months as M
import release_month as RM
import run_pipeline as RP

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "nyc-taxi-mlops-dev-000000000000-data"
SM_ARN = "arn:aws:states:us-east-1:000000000000:stateMachine:nyc-taxi-mlops-dev-ct-flow"


def key(month):
    return f"raw/yellow/year={month[:4]}/month={month[5:]}/yellow_tripdata_{month}.parquet"


def config(train_months=1):
    roles = {"2026-07": "data", "2026-08": "data", "2026-09": "data", "2026-01": "drift"}
    return {"train_months": train_months,
            "months": {m: {"role": r, "s3_key": key(m), "size_bytes": 1000 + i} for i, (m, r) in enumerate(roles.items())}}


# ---- the month rule ---------------------------------------------------------------------


def test_month_arithmetic():
    assert M.shift("2026-09", -1) == "2026-08"
    assert M.shift("2026-01", -1) == "2025-12" and M.shift("2025-12", 1) == "2026-01"
    assert M.train_window("2026-09", 1) == ["2026-08"]
    assert M.train_window("2026-02", 3) == ["2025-11", "2025-12", "2026-01"]
    with pytest.raises(ValueError):
        M.train_window("2026-09", 0)
    with pytest.raises(ValueError):
        M.parse("2026-13")


def test_month_of_key():
    assert M.month_of_key(key("2026-09")) == "2026-09"
    for bad in ("raw/yellow/year=2026/month=09/", "raw/reference/taxi_zone_lookup.csv",
                "raw/yellow/2026-09.parquet", "raw/yellow/year=2026/month=09/sub/x.parquet", None):
        assert M.month_of_key(bad) is None


@pytest.mark.parametrize("month, action, train, glue", [
    ("2026-09", "pipeline", ["2026-08"], ["2026-08", "2026-09"]),   # the release
    ("2026-08", "pipeline", ["2026-07"], ["2026-07", "2026-08"]),   # the first champion's window
    ("2026-07", "process", None, ["2026-07"]),                      # June isn't listed
    ("2026-01", "process", None, ["2026-01"]),                      # drift: never trained or tested on
    ("2026-10", "reject", None, None),                              # not in the manifest
])
def test_plan(month, action, train, glue):
    planned = M.plan(month, config())
    assert planned["action"] == action
    assert planned.get("train_months") == train and planned.get("glue_months") == glue


def test_plan_with_a_longer_window_never_includes_the_drift_month():
    assert M.plan("2026-09", config(train_months=2))["train_months"] == ["2026-07", "2026-08"]
    planned = M.plan("2026-08", config(train_months=2))  # would need 2026-06
    assert planned["action"] == "process" and "2026-06" in planned["reason"]
    cfg = config(train_months=1)
    cfg["months"]["2025-12"] = {"role": "data", "s3_key": key("2025-12"), "size_bytes": 1}
    cfg["months"]["2026-02"] = {"role": "data", "s3_key": key("2026-02"), "size_bytes": 1}
    planned = M.plan("2026-02", cfg)  # its train month is the drift month
    assert planned["action"] == "process" and "2026-01" in planned["reason"]


def test_the_repository_config_and_manifest_agree():
    """run_pipeline.py reads config/data.yaml; Terraform gives the router the
    manifest's months. Same months, same roles, same default run."""
    cfg = M.from_yaml(yaml.safe_load((ROOT / "config/data.yaml").read_text()))
    manifest = json.loads((ROOT / "config/data-manifest.json").read_text())["files"]
    from_manifest = {M.month_of_key(f["s3_key"]): f["role"] for f in manifest.values() if f["s3_key"].startswith("raw/yellow/")}
    assert {m: v["role"] for m, v in cfg["months"].items()} == from_manifest
    assert M.default_test_month(cfg) == "2026-09"
    assert M.plan("2026-09", cfg)["train_months"] == ["2026-08"]   # the run every result so far comes from


# ---- the router -----------------------------------------------------------------------------


class FakeS3:
    def __init__(self, keys):
        self.keys = set(keys)

    def head_object(self, Bucket, Key):
        if Key not in self.keys:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {}


class FakeSFN:
    def __init__(self, existing=(), race=False):
        self.existing, self.race, self.started = set(existing), race, []

    def describe_execution(self, executionArn):
        if executionArn.rsplit(":", 1)[1] not in self.existing:
            raise ClientError({"Error": {"Code": "ExecutionDoesNotExist", "Message": "no"}}, "DescribeExecution")
        return {"status": "RUNNING"}

    def start_execution(self, stateMachineArn, name, input):
        if self.race or name in self.existing:
            raise ClientError({"Error": {"Code": "ExecutionAlreadyExists", "Message": "exists"}}, "StartExecution")
        self.existing.add(name)
        self.started.append({"name": name, "input": json.loads(input)})
        return {"executionArn": f"{SM_ARN.replace(':stateMachine:', ':execution:')}:{name}"}


def s3_event(month=None, size=None, bucket=BUCKET, object_key=None):
    object_key = object_key or key(month)
    cfg = config()
    if size is None and month in cfg["months"]:
        size = cfg["months"][month]["size_bytes"]
    return {"detail-type": "Object Created", "source": "aws.s3",
            "detail": {"bucket": {"name": bucket}, "object": {"key": object_key, "size": size}}}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("DATA_BUCKET", BUCKET)
    monkeypatch.setenv("STATE_MACHINE_ARN", SM_ARN)


def route(event, s3=None, sfn=None, cfg=None):
    s3 = s3 or FakeS3([key(m) for m in ("2026-07", "2026-08", "2026-09", "2026-01")])
    sfn = sfn or FakeSFN()
    return R.handler(event, s3=s3, sfn=sfn, cfg=cfg or config()), sfn


def decisions(caplog):
    return [json.loads(r.getMessage())["decision"] for r in caplog.records if r.name == "root"]


def test_released_month_starts_one_flow(env, caplog):
    caplog.set_level("INFO")
    result, sfn = route(s3_event("2026-09"))
    assert result["action"] == "started" and result["plan"] == "pipeline"
    (start,) = sfn.started
    assert start["name"] == "month-2026-09"
    assert start["input"] == {
        "month": "2026-09", "action": "pipeline", "reason": "train on 2026-08, test on 2026-09",
        "glue_months": "2026-08,2026-09", "start_pipeline": True,
        "train_month": "2026-08", "test_month": "2026-09", "source_key": key("2026-09"),
    }
    assert decisions(caplog) == ["event received", "planned", "flow started"]


def test_the_same_month_twice_starts_one_flow(env, caplog):
    caplog.set_level("INFO")
    sfn = FakeSFN()
    first, _ = route(s3_event("2026-09"), sfn=sfn)
    second, _ = route(s3_event("2026-09"), sfn=sfn)
    assert first["action"] == "started" and second["action"] == "duplicate"
    assert len(sfn.started) == 1
    assert "ignored: this month already has a flow (duplicate event)" in decisions(caplog)


def test_two_events_at_the_same_moment_still_start_one_flow(env):
    """Both see no execution yet; StartExecution refuses the second name."""
    result, sfn = route(s3_event("2026-09"), sfn=FakeSFN(race=True))
    assert result["action"] == "duplicate" and sfn.started == []


def test_flow_input_is_deterministic(env):
    a = R.flow_input(M.plan("2026-09", config()), key("2026-09"))
    b = R.flow_input(M.plan("2026-09", config()), key("2026-09"))
    assert a == b  # identical input: a repeated StartExecution is the same request


@pytest.mark.parametrize("event, why", [
    (s3_event("2026-10", size=5), "rejected: not a month in the manifest"),
    (s3_event(object_key="raw/yellow/year=2026/month=09/other_name.parquet", size=1003), "rejected: not a month in the manifest"),
    (s3_event("2026-09", size=12), "rejected: size differs from the manifest"),
    (s3_event(object_key="raw/yellow/notes.txt", size=3), "ignored: not a monthly trip file"),
    (s3_event("2026-09", bucket="someone-elses-bucket"), "ignored: other bucket"),
])
def test_unknown_or_wrong_files_start_nothing(env, caplog, event, why):
    caplog.set_level("INFO")
    result, sfn = route(event)
    assert result["action"] in ("rejected", "ignored") and sfn.started == []
    assert decisions(caplog)[-1] == why


def test_drift_and_history_months_are_processed_without_a_pipeline(env):
    for month in ("2026-01", "2026-07"):
        result, sfn = route(s3_event(month))
        (start,) = sfn.started
        assert result["plan"] == "process"
        assert start["input"]["start_pipeline"] is False and start["input"]["glue_months"] == month
        assert start["input"]["train_month"] == "" and start["input"]["test_month"] == ""


def test_a_train_month_missing_from_raw_means_process_only(env, caplog):
    caplog.set_level("INFO")
    result, sfn = route(s3_event("2026-09"), s3=FakeS3([key("2026-09")]))
    (start,) = sfn.started
    assert result["plan"] == "process" and start["input"]["start_pipeline"] is False
    assert start["input"]["glue_months"] == "2026-09" and "2026-08 not in" in start["input"]["reason"]
    assert "train months missing from raw/: process only" in decisions(caplog)


def test_execution_arn():
    assert R.execution_arn(SM_ARN, "month-2026-09") == \
        "arn:aws:states:us-east-1:000000000000:execution:nyc-taxi-mlops-dev-ct-flow:month-2026-09"


# ---- the Step Functions definition (static checks; AWS validates it at apply) ---------------


def definition():
    text = (ROOT / "terraform/modules/ct/flow.asl.json.tftpl").read_text()
    assert "%{" not in text  # no Terraform template directives by accident
    for name, value in (("glue_job_name", "job"), ("pipeline_name", "pipe"), ("max_polls", "90"), ("max_waits", "60")):
        text = text.replace("${" + name + "}", value)
    assert "${" not in text
    return json.loads(text)


def test_flow_transitions_are_complete():
    asl = definition()
    states = asl["States"]
    assert asl["QueryLanguage"] == "JSONata" and asl["StartAt"] in states
    for name, state in states.items():
        targets = [state.get("Next"), state.get("Default")]
        targets += [c["Next"] for c in state.get("Choices", [])] + [c["Next"] for c in state.get("Catch", [])]
        for target in filter(None, targets):
            assert target in states, f"{name} -> {target}"
        if state["Type"] not in ("Succeed", "Fail", "Choice"):
            assert state.get("Next"), f"{name} has no Next"
    reachable, todo = set(), [asl["StartAt"]]
    while todo:
        name = todo.pop()
        if name in reachable:
            continue
        reachable.add(name)
        s = states[name]
        todo += [t for t in [s.get("Next"), s.get("Default")] if t]
        todo += [c["Next"] for c in s.get("Choices", []) + s.get("Catch", [])]
    assert reachable == set(states), f"unreachable: {set(states) - reachable}"


def test_flow_expressions_are_wellformed():
    for match in re.findall(r'"([^"]*\{%[^"]*)"', json.dumps(definition())):
        assert match.startswith("{%") and match.endswith("%}"), match


def test_flow_outcomes():
    states = definition()["States"]
    assert states["ProcessMonths"]["Catch"][0]["Next"] == "GlueFailed" and states["GlueFailed"]["Type"] == "Fail"
    assert states["StartPipeline"]["Catch"][0]["Next"] == "PipelineStartFailed"
    assert states["PipelineStartFailed"]["Type"] == "Fail"
    gate = states["GateOrError"]["Choices"][0]["Condition"]
    assert "BaselineGateFailed" in gate and "ChampionGateFailed" in gate
    assert states["RejectedByGate"]["Type"] == "Succeed"            # a gate saying no is not a failure
    assert states["PipelineFailed"]["Type"] == "Fail"                # any other pipeline failure alarms
    assert states["PipelineNeeded"]["Choices"][0]["Next"] == "CheckPipelineFree"   # never two runs at once
    assert states["PipelineFree"]["Choices"][0] == {"Condition": "{% $running = 0 %}", "Next": "StartPipeline"}
    retry = states["ProcessMonths"]["Retry"][0]
    assert retry["ErrorEquals"] == ["Glue.ConcurrentRunsExceededException"]
    assert retry["MaxDelaySeconds"] == 300


# Fields the Step Functions schema accepts in a JSONata state machine (ASL).
# The first real apply failed on "MaxIntervalSeconds" in a Retry, which
# terraform validate and the mocked terraform test can't see: AWS validates
# the definition only when it is created.
RETRIER_FIELDS = {"ErrorEquals", "IntervalSeconds", "MaxAttempts", "BackoffRate", "MaxDelaySeconds", "JitterStrategy"}
CATCHER_FIELDS = {"ErrorEquals", "Next", "Output", "Assign"}
CHOICE_RULE_FIELDS = {"Condition", "Next", "Output", "Assign", "Comment"}
TOP_LEVEL_FIELDS = {"Comment", "QueryLanguage", "StartAt", "States", "TimeoutSeconds", "Version"}
COMMON = {"Type", "Comment", "QueryLanguage"}
STATE_FIELDS = {
    "Task": COMMON | {"Resource", "Arguments", "Output", "Assign", "Next", "End", "Retry", "Catch",
                      "TimeoutSeconds", "TimeoutSecondsPath", "HeartbeatSeconds", "HeartbeatSecondsPath", "Credentials"},
    "Choice": COMMON | {"Choices", "Default", "Output", "Assign"},
    "Wait": COMMON | {"Seconds", "Timestamp", "Next", "End", "Output", "Assign"},
    "Pass": COMMON | {"Output", "Assign", "Next", "End"},
    "Succeed": COMMON | {"Output"},
    "Fail": COMMON | {"Error", "Cause"},
}
# JSONPath-only fields: not allowed once QueryLanguage is JSONata
JSONPATH_ONLY = {"Parameters", "ResultPath", "ResultSelector", "InputPath", "OutputPath", "Variable",
                 "SecondsPath", "TimestampPath", "ErrorPath", "CausePath"}


def test_flow_uses_only_fields_the_schema_supports():
    asl = definition()
    assert set(asl) <= TOP_LEVEL_FIELDS, set(asl) - TOP_LEVEL_FIELDS
    problems = []
    for name, state in asl["States"].items():
        allowed = STATE_FIELDS.get(state["Type"])
        if allowed is None:
            problems.append(f"{name}: state type {state['Type']} not covered by this test")
            continue
        problems += [f"{name}: {f}" for f in set(state) - allowed]
        problems += [f"{name}: JSONPath-only {f}" for f in set(state) & JSONPATH_ONLY]
        for retrier in state.get("Retry", []):
            problems += [f"{name} Retry: {f}" for f in set(retrier) - RETRIER_FIELDS]
        for catcher in state.get("Catch", []):
            problems += [f"{name} Catch: {f}" for f in set(catcher) - CATCHER_FIELDS]
        for rule in state.get("Choices", []):
            problems += [f"{name} Choices: {f}" for f in set(rule) - CHOICE_RULE_FIELDS]
    assert not problems, problems


def test_the_schema_check_catches_the_field_that_failed_the_apply():
    """The check above would have stopped the first apply's error."""
    bad = {"ErrorEquals": ["States.ALL"], "IntervalSeconds": 60, "MaxIntervalSeconds": 300}
    assert set(bad) - RETRIER_FIELDS == {"MaxIntervalSeconds"}


# ---- features.py: training windows ----------------------------------------------------


def write_month(root, year, month):
    rng = np.random.default_rng(month)
    hours = F.month_hours(year, month)
    df = pd.concat(pd.DataFrame({"zone_id": z, "pickup_hour": hours, "trips": rng.poisson(5 * z, len(hours))})
                   for z in (1, 2, 3))
    path = root / f"year={year}" / f"month={month}"
    path.mkdir(parents=True)
    df.to_parquet(path / "part-0.parquet", index=False)


@pytest.fixture
def processed(tmp_path):
    for m in (7, 8, 9):
        write_month(tmp_path, 2026, m)
    return str(tmp_path)


def test_two_month_window(processed):
    train, validation, test = F.build(processed, "2026-07,2026-08", "2026-09")
    assert set(train["pickup_hour"].dt.month) == {7, 8}
    assert validation["pickup_hour"].min() == pd.Timestamp("2026-08-25") and set(validation["pickup_hour"].dt.month) == {8}
    assert set(test["pickup_hour"].dt.month) == {9} and len(test) == 3 * 720


def test_one_month_window_is_unchanged(processed):
    single = F.build(processed, "2026-08", "2026-09")
    months = {ym: F.load_month(processed, *ym) for ym in [(2026, 8), (2026, 9)]}
    rows = F.drop_incomplete(F.add_features(F.complete_grid(months)))
    for got, want in zip(single, F.split(rows, (2026, 8), (2026, 9))):
        pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("train, test", [("2026-09", "2026-09"), ("2026-09", "2026-08"), ("", "2026-09")])
def test_bad_windows_are_refused(processed, train, test):
    with pytest.raises(ValueError):
        F.build(processed, train, test)


# ---- scripts ----------------------------------------------------------------------------


def test_run_pipeline_months_follow_the_rule():
    cfg = config()
    assert RP.months_for(None, cfg) == ("2026-08", "2026-09")
    assert RP.months_for("2026-08", cfg) == ("2026-07", "2026-08")
    assert RP.months_for("2026-09", config(train_months=2)) == ("2026-07,2026-08", "2026-09")
    for month in ("2026-07", "2026-01", "2026-10"):
        with pytest.raises(SystemExit, match="Can't train for test month"):
            RP.months_for(month, cfg)


def test_running_executions_are_found():
    class SM:
        def list_pipeline_executions(self, **kw):
            assert kw["PipelineName"] == "pipe"
            return {"PipelineExecutionSummaries": [
                {"PipelineExecutionArn": "a", "PipelineExecutionStatus": "Executing"},
                {"PipelineExecutionArn": "b", "PipelineExecutionStatus": "Succeeded"},
                {"PipelineExecutionArn": "c", "PipelineExecutionStatus": "Failed"}]}
    assert [e["PipelineExecutionArn"] for e in RP.running_executions(SM(), "pipe")] == ["a"]


def test_run_pipeline_workflow_keeps_its_concurrency_group():
    wf = yaml.safe_load((ROOT / ".github/workflows/run-pipeline.yml").read_text())
    assert wf["concurrency"] == {"group": "run-pipeline", "cancel-in-progress": False}


def test_source_months_and_hold_back():
    sources = I.load_sources()
    assert [s.month for s in sources] == ["2026-07", "2026-08", "2026-09", "2026-01", None]
    assert I.main(["--hold-back", "2099-01", "--dry-run"]) == 1   # unknown month: refused before any download


def fake_source(tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.mkdir()
    (path / "yellow_tripdata_2026-09.parquet").write_bytes(b"x")
    src = I.SourceFile("yellow_tripdata_2026-09.parquet", "https://example/x", key("2026-09"), "data")
    monkeypatch.setattr(I, "DATA_DIR", path)
    monkeypatch.setattr(I, "load_sources", lambda: [src])
    monkeypatch.setattr(I, "count_rows", lambda p: 7)
    manifest = {"files": {src.name: {"url": src.url, "sha256": I.sha256_of(path / src.name), "size_bytes": 1, "rows": 7}}}
    monkeypatch.setattr(I, "load_manifest", lambda: manifest)
    return src


class UploadS3:
    def __init__(self, sha=None):
        self.sha, self.uploads = sha, []

    def head_object(self, Bucket, Key):
        if self.sha is None:
            raise ClientError({"Error": {"Code": "404", "Message": "no"}}, "HeadObject")
        return {"Metadata": {"sha256": self.sha}}

    def upload_file(self, path, bucket, key, ExtraArgs):
        self.uploads.append(key)


def test_release_month_verifies_then_uploads(tmp_path, monkeypatch, capsys):
    src = fake_source(tmp_path, monkeypatch)
    s3 = UploadS3()
    monkeypatch.setattr("boto3.client", lambda name: s3)
    assert RM.main(["2026-09", "--bucket", BUCKET]) == 0
    assert s3.uploads == [src.s3_key] and "Released 2026-09" in capsys.readouterr().out


def test_release_month_skips_identical_content_unless_forced(tmp_path, monkeypatch, capsys):
    src = fake_source(tmp_path, monkeypatch)
    s3 = UploadS3(sha=I.sha256_of(src.local_path))
    monkeypatch.setattr("boto3.client", lambda name: s3)
    assert RM.main(["2026-09", "--bucket", BUCKET]) == 0
    assert s3.uploads == [] and "no new event" in capsys.readouterr().out
    assert RM.main(["2026-09", "--bucket", BUCKET, "--force"]) == 0
    assert s3.uploads == [src.s3_key]


def test_release_month_refuses_unknown_months_and_bad_files(tmp_path, monkeypatch, capsys):
    fake_source(tmp_path, monkeypatch)
    assert RM.main(["2026-10", "--dry-run"]) == 1
    assert "not a month in config/data.yaml" in capsys.readouterr().err
    monkeypatch.setattr(I, "count_rows", lambda p: 6)  # row count no longer matches the manifest
    assert RM.main(["2026-09", "--dry-run"]) == 1
