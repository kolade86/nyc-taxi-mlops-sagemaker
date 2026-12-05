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


def all_steps(steps):
    """Every step, including those nested in condition steps' branches."""
    for s in steps:
        yield s
        if s["Type"] == "Condition":
            yield from all_steps(s["Arguments"]["IfSteps"] + s["Arguments"]["ElseSteps"])


def step(definition, name):
    return {s["Name"]: s for s in all_steps(definition["Steps"])}[name]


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
    condition = step(definition, "BaselineGate")["Arguments"]["Conditions"][0]
    assert condition["Type"] == "GreaterThanOrEqualTo"
    assert condition["LeftValue"]["Std:JsonGet"]["Path"] == "improvement.mae_vs_baseline"
    assert condition["RightValue"] == {"Get": "Parameters.MinImprovement"}
    assert parameter_types(definition)["MinImprovement"] == "Float"


# ---- champion-challenger ---------------------------------------------------------


def test_min_champion_improvement_parameter(definition):
    params = {p["Name"]: p for p in definition["Parameters"]}
    assert params["MinChampionImprovement"]["Type"] == "Float"
    assert params["MinChampionImprovement"]["DefaultValue"] == 0.0  # no worse than the champion


def test_gates_run_in_order_and_both_must_pass(definition):
    """Evaluate -> BaselineGate -> ChampionGate -> Register; each gate's else
    branch is its own Fail step."""
    top = [s["Name"] for s in definition["Steps"]]
    assert top == ["Features", "Train", "Evaluate", "BaselineGate"]
    baseline = step(definition, "BaselineGate")["Arguments"]
    assert [s["Name"] for s in baseline["IfSteps"]] == ["ChampionGate"]
    assert [s["Name"] for s in baseline["ElseSteps"]] == ["BaselineGateFailed"]
    champion = step(definition, "ChampionGate")["Arguments"]
    assert [s["Name"] for s in champion["IfSteps"]] == ["Register"]
    assert [s["Name"] for s in champion["ElseSteps"]] == ["ChampionGateFailed"]


def test_champion_gate_condition(definition):
    (condition,) = step(definition, "ChampionGate")["Arguments"]["Conditions"]
    assert condition["Type"] == "Or"
    no_champion, comparison = condition["Conditions"]
    assert no_champion["Type"] == "Equals"
    assert no_champion["LeftValue"]["Std:JsonGet"]["Path"] == "champion.version" and no_champion["RightValue"] == 0
    assert comparison["Type"] == "GreaterThanOrEqualTo"
    assert comparison["LeftValue"]["Std:JsonGet"]["Path"] == "champion_gate.improvement_mae"
    assert comparison["RightValue"] == {"Get": "Parameters.MinChampionImprovement"}


def test_fail_messages_come_from_the_evaluation(definition):
    """evaluate.py writes each gate's message (which gate, by how much)."""
    baseline = step(definition, "BaselineGateFailed")["Arguments"]["ErrorMessage"]
    champion = step(definition, "ChampionGateFailed")["Arguments"]["ErrorMessage"]
    assert baseline["Std:JsonGet"]["Path"] == "quality_gate.message"
    assert champion["Std:JsonGet"]["Path"] == "champion_gate.message"


def test_evaluate_gets_champion_arguments(definition):
    args = step(definition, "Evaluate")["Arguments"]["AppSpecification"]["ContainerArguments"]
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--model-package-group"] == "test-zone-demand"   # looked up at run time
    assert pairs["--region"] == "us-east-1"
    assert pairs["--min-champion-improvement"] == {"Std:Join": {"On": "", "Values": [{"Get": "Parameters.MinChampionImprovement"}]}}
    assert pairs["--min-improvement"] == {"Std:Join": {"On": "", "Values": [{"Get": "Parameters.MinImprovement"}]}}


def test_register_records_the_champion_comparison(definition):
    meta = step(definition, "Register")["Arguments"]["CustomerMetadataProperties"]
    for key in ("champion_version", "champion_mae", "challenger_mae", "champion_gate"):
        assert meta[key]["Std:JsonGet"]["Path"] == f"registry_metadata.{key}"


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
