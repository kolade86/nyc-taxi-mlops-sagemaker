"""Build the SageMaker pipeline definition offline and check its types.

Regression test for the first real run, where CreatePipeline rejected
"Cannot assign property reference [Parameters.Eta] to argument of type
[String]": hyperparameters (and other string-only fields) must never receive
an Integer/Float pipeline parameter directly.

No AWS: fake credentials and an unreachable endpoint, so any SDK call that
tried to reach AWS would fail the test.
"""

import json

import pytest


@pytest.fixture(scope="module")
def definition():
    mp = pytest.MonkeyPatch()
    for var in ("AWS_PROFILE", "AWS_SESSION_TOKEN"):
        mp.delenv(var, raising=False)
    mp.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEFAKEFAKEFAKE")
    mp.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    mp.setenv("AWS_DEFAULT_REGION", "us-east-1")
    mp.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9")
    mp.setenv("AWS_MAX_ATTEMPTS", "1")
    mp.setenv("AWS_CONFIG_FILE", "nonexistent")
    mp.setenv("AWS_SHARED_CREDENTIALS_FILE", "nonexistent")

    import pipeline

    built = pipeline.build_pipeline(
        name="test-zone-demand",
        role_arn="arn:aws:iam::000000000000:role/test",
        region="us-east-1",
        artifacts_bucket="artifacts-bucket",
        code_prefix="s3://artifacts-bucket/pipeline/code/test",
        model_package_group="test-zone-demand",
        data_bucket_default="data-bucket",
        train_month_default="2026-08",
        test_month_default="2026-09",
    )
    yield json.loads(built.definition())
    mp.undo()


def parameter_types(definition):
    return {p["Name"]: p["Type"] for p in definition["Parameters"]}


def is_string_typed(value, types) -> bool:
    """A string literal, a Join (always a string), a String parameter, the
    execution ID, or a JsonGet of a value evaluate.py writes as a string."""
    if isinstance(value, str):
        return True
    if isinstance(value, dict) and set(value) in ({"Std:Join"}, {"Std:JsonGet"}):
        return True
    if isinstance(value, dict) and set(value) == {"Get"}:
        ref = value["Get"]
        if ref == "Execution.PipelineExecutionId":
            return True
        if ref.startswith("Parameters."):
            return types[ref.split(".", 1)[1]] == "String"
    return False


def step(definition, name):
    steps = {s["Name"]: s for s in definition["Steps"]}
    gate = steps["QualityGate"]["Arguments"]
    steps.update({s["Name"]: s for s in gate["IfSteps"] + gate["ElseSteps"]})
    return steps[name]


def test_every_hyperparameter_is_string_typed(definition):
    types = parameter_types(definition)
    hyperparameters = step(definition, "Train")["Arguments"]["HyperParameters"]
    assert hyperparameters, "no hyperparameters found"
    bad = {k: v for k, v in hyperparameters.items() if not is_string_typed(v, types)}
    assert not bad, f"hyperparameters that are not strings: {bad}"


def test_numeric_hyperparameters_are_still_tunable(definition):
    """The fix must keep NumRound/MaxDepth/Eta as pipeline parameters."""
    types = parameter_types(definition)
    assert types["NumRound"] == "Integer" and types["MaxDepth"] == "Integer"
    assert types["Eta"] == "Float"
    hp = json.dumps(step(definition, "Train")["Arguments"]["HyperParameters"])
    for name in ("NumRound", "MaxDepth", "Eta"):
        assert f"Parameters.{name}" in hp


def test_other_string_fields_are_string_typed(definition):
    """Processing arguments, environments and model metadata take strings too."""
    types = parameter_types(definition)
    fields = []
    for name in ("Features", "Evaluate"):
        args = step(definition, name)["Arguments"]
        fields += args["AppSpecification"].get("ContainerArguments", [])
        fields += list(args.get("Environment", {}).values())
    fields += list(step(definition, "Train")["Arguments"].get("Environment", {}).values())
    register = step(definition, "Register")["Arguments"]
    fields += list(register.get("CustomerMetadataProperties", {}).values())
    for container in register["InferenceSpecification"]["Containers"]:
        fields += list(container.get("Environment", {}).values())
    bad = [f for f in fields if not is_string_typed(f, types)]
    assert not bad, f"non-string values in string fields: {bad}"


def test_gate_compares_numbers(definition):
    condition = step(definition, "QualityGate")["Arguments"]["Conditions"][0]
    assert condition["Type"] == "GreaterThanOrEqualTo"
    assert condition["RightValue"] == {"Get": "Parameters.MinImprovement"}
    assert parameter_types(definition)["MinImprovement"] == "Float"


# ---- stage 4: MLflow and per-execution outputs ---------------------------------


def test_mlflow_tracking_arn_parameter(definition):
    params = {p["Name"]: p for p in definition["Parameters"]}
    assert params["MlflowTrackingArn"]["Type"] == "String"
    assert params["MlflowTrackingArn"]["DefaultValue"] == "none"  # tracking off unless given


def test_evaluate_gets_mlflow_arguments(definition):
    args = step(definition, "Evaluate")["Arguments"]["AppSpecification"]["ContainerArguments"]
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--mlflow-tracking-arn"] == {"Get": "Parameters.MlflowTrackingArn"}
    assert pairs["--run-name"] == {"Get": "Execution.PipelineExecutionId"}
    assert pairs["--experiment-name"] == "test-zone-demand"
    assert pairs["--git-sha"] == {"Get": "Parameters.GitSha"}
    assert pairs["--train-month"] == {"Get": "Parameters.TrainMonth"}
    hp = json.dumps(pairs["--hyperparameters"])
    for name in ("objective", "num_round", "max_depth", "eta", "Parameters.NumRound", "Parameters.Eta"):
        assert name in hp


def test_register_records_mlflow_run_id(definition):
    meta = step(definition, "Register")["Arguments"]["CustomerMetadataProperties"]
    assert meta["git_sha"] == {"Get": "Parameters.GitSha"}
    assert meta["mlflow_run_id"]["Std:JsonGet"]["Path"] == "mlflow.run_id"


def test_step_outputs_are_per_execution(definition):
    """Every S3 output path contains the execution ID, so runs never overwrite each other."""
    outputs = []
    for name in ("Features", "Evaluate"):
        for out in step(definition, name)["Arguments"]["ProcessingOutputConfig"]["Outputs"]:
            outputs.append((name, out["OutputName"], out["S3Output"]["S3Uri"]))
    outputs.append(("Train", "model", step(definition, "Train")["Arguments"]["OutputDataConfig"]["S3OutputPath"]))
    for step_name, output_name, uri in outputs:
        assert "Execution.PipelineExecutionId" in json.dumps(uri), (step_name, output_name, uri)


def test_model_metrics_point_at_this_runs_evaluation(definition):
    """ModelMetrics uses the Evaluate step's own output URI (per execution), not a fixed path."""
    stats = step(definition, "Register")["Arguments"]["ModelMetrics"]["ModelQuality"]["Statistics"]
    values = stats["S3Uri"]["Std:Join"]["Values"]
    assert values[0] == {"Get": "Steps.Evaluate.ProcessingOutputConfig.Outputs['evaluation'].S3Output.S3Uri"}
    assert values[1] == "evaluation.json"
