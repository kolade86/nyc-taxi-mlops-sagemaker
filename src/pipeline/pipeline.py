"""SageMaker Pipeline: features -> train -> evaluate -> quality gate -> register.

Built with the SageMaker Python SDK v3 (sagemaker-mlops workflow classes).
This module only builds the pipeline definition; scripts/run_pipeline.py
uploads the step scripts, upserts the pipeline and starts executions.

    Features (processing, pandas)
        reads processed/zone_hourly for the train and test months, builds
        lag features, writes train / validation / test CSVs
    Train (built-in XGBoost, count:poisson, early stopping on validation)
    Evaluate (processing, same XGBoost image)
        MAE / RMSE / WAPE for the model (challenger), the "same hour last
        week" baseline and the champion (latest Approved version, found at
        run time, scored on the same test rows) -> evaluation.json
    BaselineGate (condition)
        challenger MAE at least MinImprovement (default 5%) below baseline?
        no  -> BaselineGateFailed, message says by how much
    ChampionGate (condition)
        no champion, or challenger MAE improvement over the champion at least
        MinChampionImprovement (default 0: no worse; a tie passes)?
        yes -> Register (model package, PendingManualApproval)
        no  -> ChampionGateFailed, message says by how much
"""

from __future__ import annotations

import os

# SDK v3's ModelTrainer validates the execution role when it is constructed,
# by calling iam:SimulatePrincipalPolicy against a generic list of actions
# that assumes broad, account-wide policies. Our role is deliberately scoped
# (terraform/modules/iam) and could fail that generic check, and building a
# definition should not need IAM calls at all. Skip the client-side check;
# SageMaker itself still enforces the role's permissions at run time.
os.environ.setdefault("SAGEMAKER_VALIDATE_ROLE", "false")

from sagemaker.core import image_uris  # noqa: E402  (after the env setting)
from sagemaker.core.model_metrics import MetricsSource, ModelMetrics
from sagemaker.core.processing import ScriptProcessor
from sagemaker.core.shapes import (
    Channel,
    DataSource,
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
    S3DataSource,
)
from sagemaker.core.workflow.conditions import ConditionEquals, ConditionGreaterThanOrEqualTo, ConditionOr
from sagemaker.core.workflow.execution_variables import ExecutionVariables
from sagemaker.core.workflow.functions import Join, JsonGet
from sagemaker.core.workflow.parameters import (
    ParameterFloat,
    ParameterInteger,
    ParameterString,
)
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import PropertyFile
from sagemaker.mlops.workflow.condition_step import ConditionStep
from sagemaker.mlops.workflow.fail_step import FailStep
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train.configs import Compute, OutputDataConfig, StoppingCondition
from sagemaker.train.model_trainer import ModelTrainer

# Newest built-in XGBoost version listed by the SDK. Training, evaluation and
# the registered model all use this one image, so the model is read back by
# the same XGBoost version that wrote it.
XGBOOST_VERSION = "3.2-0"

# Paths inside the processing containers
PROC = "/opt/ml/processing"


def xgboost_image(region: str) -> str:
    return image_uris.retrieve(framework="xgboost", region=region, version=XGBOOST_VERSION)


# SDK defaults config with telemetry turned off. Passing it to the session
# also means no user/admin SDK config files are picked up, so a definition
# depends only on this code.
SDK_CONFIG = {
    "SchemaVersion": "1.0",
    "SageMaker": {"PythonSDK": {"Modules": {"TelemetryOptOut": True}}},
}


def make_session(region: str, artifacts_bucket: str) -> PipelineSession:
    """PipelineSession for this region, artifacts bucket as default bucket."""
    import boto3

    return PipelineSession(
        boto_session=boto3.Session(region_name=region),
        default_bucket=artifacts_bucket,
        sagemaker_config=SDK_CONFIG,
    )


def build_pipeline(
    *,
    name: str,
    role_arn: str,
    region: str,
    artifacts_bucket: str,
    code_prefix: str,
    model_package_group: str,
    data_bucket_default: str,
    train_month_default: str,
    test_month_default: str,
    mlflow_tracking_arn_default: str = "none",
    git_sha_default: str = "unknown",
    session: PipelineSession | None = None,
) -> Pipeline:
    """Return the pipeline definition.

    code_prefix: S3 URI prefix holding features.py and evaluate.py, uploaded
    beforehand by run_pipeline.py (so building the definition uploads nothing).
    """
    session = session or make_session(region, artifacts_bucket)
    image = xgboost_image(region)

    # ---- Parameters: defaults here, overridable per execution ---------------
    data_bucket = ParameterString("DataBucket", default_value=data_bucket_default)
    # TrainMonth: "YYYY-MM", or a comma-separated train window (the month
    # rule in config/data.yaml decides; see src/ct/months.py)
    train_month = ParameterString("TrainMonth", default_value=train_month_default)
    test_month = ParameterString("TestMonth", default_value=test_month_default)
    processing_instance = ParameterString("ProcessingInstanceType", default_value="ml.m5.large")
    training_instance = ParameterString("TrainingInstanceType", default_value="ml.m5.large")
    num_round = ParameterInteger("NumRound", default_value=500)
    max_depth = ParameterInteger("MaxDepth", default_value=6)
    eta = ParameterFloat("Eta", default_value=0.1)
    min_improvement = ParameterFloat("MinImprovement", default_value=0.05)
    # Champion gate: 1 - challenger MAE / champion MAE must be at least this.
    # 0.0 = no worse than the champion (a tie passes: see docs/runbook.md,
    # "Champion gate rule"); 0.01 would demand 1% better; -0.01 would
    # tolerate 1% worse.
    min_champion_improvement = ParameterFloat("MinChampionImprovement", default_value=0.0)
    # The commit of the code uploaded with this definition, so executions
    # started without parameters (continuous training) record it too
    git_sha = ParameterString("GitSha", default_value=git_sha_default)
    # MLflow App ARN (= tracking URI). "none" turns tracking off; tracking
    # problems never fail the pipeline (see evaluate.py).
    mlflow_arn = ParameterString("MlflowTrackingArn", default_value=mlflow_tracking_arn_default)

    # Every execution writes under its own prefix, so no run overwrites
    # another's features, model or evaluation.json:
    #   s3://<artifacts>/pipeline/<name>/<execution id>/{features,models,evaluation}/
    execution_id = ExecutionVariables.PIPELINE_EXECUTION_ID
    run_prefix = Join(on="/", values=["s3:/", artifacts_bucket, "pipeline", name, execution_id])

    # ---- 1. Features --------------------------------------------------------
    # The whole processed/zone_hourly/ prefix is mounted; features.py reads
    # only the TrainMonth and TestMonth partitions from it.
    features_processor = ScriptProcessor(
        role=role_arn,
        image_uri=image,
        command=["python3"],
        instance_type=processing_instance,
        instance_count=1,
        base_job_name=f"{name}-features",
        sagemaker_session=session,
    )
    features_args = features_processor.run(
        code=f"{code_prefix}/features.py",
        inputs=[
            ProcessingInput(
                input_name="zone_hourly",
                s3_input=ProcessingS3Input(
                    s3_uri=Join(on="/", values=["s3:/", data_bucket, "processed", "zone_hourly"]),
                    local_path=f"{PROC}/input",
                    s3_data_type="S3Prefix",
                    s3_input_mode="File",
                ),
            )
        ],
        outputs=[
            _output(name, f"{PROC}/{channel}", Join(on="/", values=[run_prefix, "features", channel]))
            for channel in ("train", "validation", "test", "test_with_header")
        ],
        arguments=[
            "--input-dir", f"{PROC}/input",
            "--output-dir", PROC,
            "--train-month", train_month,
            "--test-month", test_month,
        ],
    )
    step_features = ProcessingStep(name="Features", step_args=features_args)

    def features_uri(channel: str):
        return step_features.properties.ProcessingOutputConfig.Outputs[channel].S3Output.S3Uri

    # ---- 2. Train -----------------------------------------------------------
    hyperparameters = {
        # Trip counts are non-negative whole numbers, often zero:
        # Poisson regression models exactly that kind of target.
        "objective": "count:poisson",
        # Early stopping watches the last eval_metric on the validation
        # channel; MAE is also what the quality gate compares.
        "eval_metric": "mae",
        "early_stopping_rounds": 20,
        # CreateTrainingJob takes every hyperparameter as a string, and
        # CreatePipeline rejects a numeric parameter in a string field.
        # The parameters stay Integer/Float (typed and validated in
        # Studio); .to_string() converts them when the job starts.
        # tests/test_pipeline_definition.py guards this.
        "num_round": num_round.to_string(),
        "max_depth": max_depth.to_string(),
        "eta": eta.to_string(),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
    }
    trainer = ModelTrainer(
        sagemaker_session=session,
        role=role_arn,
        training_image=image,
        base_job_name=f"{name}-train",
        compute=Compute(instance_type=training_instance, instance_count=1, volume_size_in_gb=30),
        stopping_condition=StoppingCondition(max_runtime_in_seconds=3600),
        output_data_config=OutputDataConfig(
            s3_output_path=Join(on="/", values=[run_prefix, "models"])
        ),
        hyperparameters=hyperparameters,
    )
    train_args = trainer.train(
        input_data_config=[
            _csv_channel("train", features_uri("train")),
            _csv_channel("validation", features_uri("validation")),
        ]
    )
    step_train = TrainingStep(name="Train", step_args=train_args)
    model_data = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # ---- 3. Evaluate --------------------------------------------------------
    evaluation_report = PropertyFile(
        name="EvaluationReport", output_name="evaluation", path="evaluation.json"
    )
    eval_processor = ScriptProcessor(
        role=role_arn,
        image_uri=image,
        command=["python3"],
        instance_type=processing_instance,
        instance_count=1,
        base_job_name=f"{name}-evaluate",
        sagemaker_session=session,
    )
    eval_args = eval_processor.run(
        code=f"{code_prefix}/evaluate.py",
        inputs=[
            _input("model", model_data, f"{PROC}/model"),
            _input("test", features_uri("test_with_header"), f"{PROC}/test"),
        ],
        outputs=[
            _output(name, f"{PROC}/evaluation", Join(on="/", values=[run_prefix, "evaluation"]), "evaluation")
        ],
        arguments=[
            "--model-dir", f"{PROC}/model",
            "--test-dir", f"{PROC}/test",
            "--output-dir", f"{PROC}/evaluation",
            # Gate thresholds, so evaluate.py records the same decisions the
            # condition steps make (evaluation.json, MLflow, Fail messages)
            "--min-improvement", min_improvement.to_string(),
            "--min-champion-improvement", min_champion_improvement.to_string(),
            # Where to find the champion (latest Approved version), at run time
            "--model-package-group", model_package_group,
            "--region", region,
            # MLflow run: one per execution, named after the execution ID
            "--mlflow-tracking-arn", mlflow_arn,
            "--experiment-name", name,
            "--run-name", execution_id,
            "--git-sha", git_sha,
            "--train-month", train_month,
            "--test-month", test_month,
            "--hyperparameters", _hyperparameters_arg(hyperparameters),
        ],
    )
    step_evaluate = ProcessingStep(
        name="Evaluate", step_args=eval_args, property_files=[evaluation_report]
    )

    def report(path: str) -> JsonGet:
        return JsonGet(step_name=step_evaluate.name, property_file=evaluation_report, json_path=path)

    # ---- 4. Register (only reached if the gate passes) ----------------------
    evaluation_uri = Join(
        on="/",
        values=[
            step_evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
            "evaluation.json",
        ],
    )
    model_builder = ModelBuilder(
        image_uri=image,
        s3_model_data_url=model_data,
        role_arn=role_arn,
        sagemaker_session=session,
        # Built-in algorithm image: no inference code to package. Without
        # this, the deprecated default {"auto": True} sends ModelBuilder down
        # its code-upload path, which probes S3 while building the definition.
        dependencies=None,
    )
    register_args = model_builder.register(
        model_package_group_name=model_package_group,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.m5.large"],
        transform_instances=["ml.m5.large"],
        approval_status="PendingManualApproval",
        model_metrics=ModelMetrics(
            model_statistics=MetricsSource(s3_uri=evaluation_uri, content_type="application/json")
        ),
        customer_metadata_properties={
            "git_sha": git_sha,
            # Trace a registered version back to its MLflow run ("none" if
            # tracking was off or MLflow was unreachable)
            "mlflow_run_id": report("mlflow.run_id"),
            # Champion comparison (strings written by evaluate.py)
            "champion_version": report("registry_metadata.champion_version"),
            "champion_mae": report("registry_metadata.champion_mae"),
            "challenger_mae": report("registry_metadata.challenger_mae"),
            "champion_gate": report("registry_metadata.champion_gate"),
        },
        description="Zone-hour taxi demand, XGBoost count:poisson",
    )
    step_register = ModelStep(name="Register", step_args=register_args)

    # ---- 5. Gates: baseline, then champion ----------------------------------
    # evaluate.py writes improvement = 1 - challenger MAE / other MAE, so each
    # gate is a single comparison (conditions can compare but not compute).
    # The Fail messages are written by evaluate.py from the same numbers and
    # thresholds, so they say which gate failed and by how much.
    step_champion_failed = FailStep(name="ChampionGateFailed", error_message=report("champion_gate.message"))
    step_champion_gate = ConditionStep(
        name="ChampionGate",
        conditions=[
            ConditionOr(conditions=[
                # No Approved version yet: the baseline gate alone decides
                ConditionEquals(left=report("champion.version"), right=0),
                ConditionGreaterThanOrEqualTo(
                    left=report("champion_gate.improvement_mae"), right=min_champion_improvement
                ),
            ])
        ],
        if_steps=[step_register],
        else_steps=[step_champion_failed],
    )
    step_baseline_failed = FailStep(name="BaselineGateFailed", error_message=report("quality_gate.message"))
    step_baseline_gate = ConditionStep(
        name="BaselineGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=report("improvement.mae_vs_baseline"), right=min_improvement
            )
        ],
        if_steps=[step_champion_gate],
        else_steps=[step_baseline_failed],
    )

    return Pipeline(
        name=name,
        parameters=[
            data_bucket, train_month, test_month,
            processing_instance, training_instance,
            num_round, max_depth, eta, min_improvement, min_champion_improvement, git_sha, mlflow_arn,
        ],
        steps=[step_features, step_train, step_evaluate, step_baseline_gate],
        sagemaker_session=session,
    )


# ---- small helpers ----------------------------------------------------------


def _hyperparameters_arg(hyperparameters: dict) -> Join:
    """"key=value;key=value" for evaluate.py, built from the same dict the
    training job gets, so MLflow records exactly what was trained with."""
    return Join(on=";", values=[Join(on="=", values=[k, v]) for k, v in hyperparameters.items()])


def _input(input_name, s3_uri, local_path) -> ProcessingInput:
    return ProcessingInput(
        input_name=input_name,
        s3_input=ProcessingS3Input(
            s3_uri=s3_uri, local_path=local_path, s3_data_type="S3Prefix", s3_input_mode="File"
        ),
    )


def _output(pipeline_name, local_path, s3_uri, output_name=None) -> ProcessingOutput:
    return ProcessingOutput(
        output_name=output_name or local_path.rsplit("/", 1)[-1],
        s3_output=ProcessingS3Output(s3_uri=s3_uri, local_path=local_path, s3_upload_mode="EndOfJob"),
    )


def _csv_channel(channel_name, s3_uri) -> Channel:
    """A training channel of headerless CSV, label in the first column."""
    return Channel(
        channel_name=channel_name,
        content_type="text/csv",
        data_source=DataSource(
            s3_data_source=S3DataSource(
                s3_data_type="S3Prefix", s3_uri=s3_uri, s3_data_distribution_type="FullyReplicated"
            )
        ),
    )
