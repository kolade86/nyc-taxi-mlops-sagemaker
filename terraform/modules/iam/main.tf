locals {
  name_prefix = "${var.project_name}-${var.environment}"
  bucket_arns = [var.data_bucket_arn, var.artifacts_bucket_arn]
}

# =============================================================================
# SageMaker execution role
# =============================================================================
# Deliberately no AmazonSageMakerFullAccess: that policy grants broad S3, ECR,
# iam:PassRole and more across the whole account. This role gets only what a
# processing, training or inference job needs today. Later stages (pipelines,
# endpoints) add statements here as they need them.

data "aws_iam_policy_document" "sagemaker_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }

    # Confused-deputy guard: only SageMaker acting for this account
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "sagemaker_execution" {
  name               = "${local.name_prefix}-sagemaker-execution"
  description        = "SageMaker jobs and endpoints for ${var.project_name}"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume.json
}

data "aws_iam_policy_document" "sagemaker_execution" {
  statement {
    sid       = "ListProjectBuckets"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = local.bucket_arns
  }

  statement {
    sid = "ReadWriteProjectObjects"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
    ]
    resources = [for arn in local.bucket_arns : "${arn}/*"]
  }

  statement {
    sid = "SageMakerLogs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = [
      "arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/sagemaker/*",
      "arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/sagemaker/*:log-stream:*",
    ]
  }

  # GetAuthorizationToken does not support resource-level permissions
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  # Built-in algorithm images (e.g. XGBoost) live in AWS-owned accounts that
  # differ per region, so the account is a wildcard. A pull still only works
  # where the repository policy allows this account, which the AWS-owned
  # SageMaker repositories do.
  statement {
    sid = "PullBuiltInAlgorithmImages"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = ["arn:aws:ecr:${var.aws_region}:*:repository/*"]
  }

  # ---- SageMaker Pipeline (stage 3) ----------------------------------------
  # The same role runs the pipeline and its jobs. SageMaker Pipelines names
  # the jobs it starts "pipelines-<execution id>-<step>-<suffix>", so job
  # permissions are limited to that prefix.

  # Start, watch and (when an execution is stopped) stop the Features and
  # Evaluate processing jobs and the Train training job.
  statement {
    sid = "PipelineJobs"
    actions = [
      "sagemaker:CreateProcessingJob",
      "sagemaker:DescribeProcessingJob",
      "sagemaker:StopProcessingJob",
      "sagemaker:CreateTrainingJob",
      "sagemaker:DescribeTrainingJob",
      "sagemaker:StopTrainingJob",
    ]
    resources = [
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:processing-job/pipelines-*",
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:training-job/pipelines-*",
    ]
  }

  # Register step, part 1: before adding a version, the Pipelines
  # RegisterModel step always calls CreateModelPackageGroup (with the
  # pipeline's tags) to make sure the group exists. The group already exists
  # (Terraform creates it), so that call only gets "already exists" back,
  # which the step ignores, but IAM still checks Create and AddTags on the
  # group first. Allowed on this one group's ARN only; no other group can be
  # created or tagged.
  statement {
    sid = "EnsureProjectGroup"
    actions = [
      "sagemaker:CreateModelPackageGroup",
      "sagemaker:DescribeModelPackageGroup",
      "sagemaker:AddTags",
    ]
    resources = [
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:model-package-group/${var.model_package_group_name}",
    ]
  }

  # Register step, part 2: add a version to that group and read versions
  # back. IAM authorizes both against the version's ARN,
  # model-package/<group>/<n>, never the group's.
  statement {
    sid = "RegisterInProjectGroup"
    actions = [
      "sagemaker:CreateModelPackage",
      "sagemaker:DescribeModelPackage",
    ]
    resources = [
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:model-package/${var.model_package_group_name}/*",
    ]
  }

  # Champion-challenger (Evaluate step): find the latest Approved version.
  # ListModelPackages has no resource-level permissions (the IAM simulator
  # denies it on the group's and the versions' ARNs and allows it only on
  # "*"); it returns version metadata (ARN, number, status), nothing else.
  # The champion is then read with DescribeModelPackage (RegisterInProjectGroup,
  # this group's versions only) and its model.tar.gz from the artifacts
  # bucket (ReadWriteProjectObjects).
  statement {
    sid       = "FindChampionVersion"
    actions   = ["sagemaker:ListModelPackages"]
    resources = ["*"]
  }

  # Pipelines tags the jobs and model packages it creates (with the
  # execution ARN); creating a resource with tags needs AddTags on it.
  statement {
    sid     = "TagPipelineResources"
    actions = ["sagemaker:AddTags"]
    resources = [
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:processing-job/pipelines-*",
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:training-job/pipelines-*",
      "arn:aws:sagemaker:${var.aws_region}:${var.account_id}:model-package/${var.model_package_group_name}/*",
    ]
  }

  # Each job is created with this same role as its execution role, which
  # counts as passing the role. Only to SageMaker, and only this role.
  statement {
    sid       = "PassSelfToSageMaker"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.sagemaker_execution.arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }

  # Training jobs publish their metrics (train/validation MAE per round) to
  # CloudWatch; listed in the AWS execution-role requirements for
  # CreateTrainingJob. PutMetricData has no resource ARNs, so it is limited
  # to SageMaker's namespaces instead.
  statement {
    sid       = "TrainingMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]

    condition {
      test     = "StringLike"
      variable = "cloudwatch:namespace"
      values   = ["/aws/sagemaker/*"]
    }
  }
}

resource "aws_iam_role_policy" "sagemaker_execution" {
  name   = "least-privilege"
  role   = aws_iam_role.sagemaker_execution.id
  policy = data.aws_iam_policy_document.sagemaker_execution.json
}

# ---- MLflow tracking (stage 4) ----------------------------------------------
# The Evaluate step logs one MLflow run per pipeline execution. For an MLflow
# *App* every MLflow REST call (create experiment, create run, log
# params/metrics, ...) is authorized as one action, sagemaker:CallMlflowAppApi,
# on the app's ARN. (The per-call sagemaker-mlflow:* actions apply to MLflow
# tracking servers only.) Artifacts are uploaded straight to the app's S3
# artifact store, s3://<artifacts bucket>/mlflow/, which the
# ReadWriteProjectObjects statement above already allows.
#
# A separate policy so it can be left out when no app is in use; count must be
# known at plan time, hence the boolean next to the ARN list.
data "aws_iam_policy_document" "sagemaker_mlflow" {
  statement {
    sid       = "LogToProjectMlflowApp"
    actions   = ["sagemaker:CallMlflowAppApi"]
    resources = var.mlflow_app_arns
  }
}

resource "aws_iam_role_policy" "sagemaker_mlflow" {
  count = var.mlflow_enabled ? 1 : 0

  name   = "mlflow-tracking"
  role   = aws_iam_role.sagemaker_execution.id
  policy = data.aws_iam_policy_document.sagemaker_mlflow.json
}

# =============================================================================
# MLflow App role
# =============================================================================
# The MLflow App assumes this role to read and write its artifact store. It
# can reach nothing but the mlflow/ prefix of the artifacts bucket. No
# SageMaker permissions: the app's automatic model registration is off.

data "aws_iam_policy_document" "mlflow_app_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "mlflow_app" {
  name               = "${local.name_prefix}-mlflow-app"
  description        = "MLflow App for ${var.project_name}: artifact store access only"
  assume_role_policy = data.aws_iam_policy_document.mlflow_app_assume.json
}

data "aws_iam_policy_document" "mlflow_app" {
  # Find the bucket's region (S3 clients ask before the first request)
  statement {
    sid       = "ArtifactBucketLocation"
    actions   = ["s3:GetBucketLocation"]
    resources = [var.artifacts_bucket_arn]
  }

  # List artifacts, but only under mlflow/ (the UI's artifact browser)
  statement {
    sid       = "ListArtifactPrefix"
    actions   = ["s3:ListBucket"]
    resources = [var.artifacts_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["mlflow/", "mlflow/*"]
    }
  }

  # Read, write and delete (when a run is deleted) artifacts under mlflow/
  statement {
    sid = "ReadWriteArtifacts"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
    ]
    resources = ["${var.artifacts_bucket_arn}/mlflow/*"]
  }
}

resource "aws_iam_role_policy" "mlflow_app" {
  name   = "artifact-store"
  role   = aws_iam_role.mlflow_app.id
  policy = data.aws_iam_policy_document.mlflow_app.json
}

# =============================================================================
# Deployment Lambda role (stage 5)
# =============================================================================
# The Lambda that deploys approved model versions. Everything it creates is
# named after the endpoint: model <endpoint>-v<n>, endpoint config
# <endpoint>-v<n>-<timestamp>, endpoint <endpoint>. The resource types per
# action were checked with the IAM policy simulator.

locals {
  sagemaker_arn_prefix = "arn:aws:sagemaker:${var.aws_region}:${var.account_id}"
}

data "aws_iam_policy_document" "deploy_lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "deploy_lambda" {
  name               = "${local.name_prefix}-deploy-lambda"
  description        = "Deploys approved ${var.model_package_group_name} versions to the endpoint"
  assume_role_policy = data.aws_iam_policy_document.deploy_lambda_assume.json
}

data "aws_iam_policy_document" "deploy_lambda" {
  # Re-read the approved version (status, group, git SHA, MLflow run ID)
  # instead of trusting the event alone
  statement {
    sid       = "ReadApprovedPackage"
    actions   = ["sagemaker:DescribeModelPackage"]
    resources = ["${local.sagemaker_arn_prefix}:model-package/${var.model_package_group_name}/*"]
  }

  # Create the SageMaker model for a version (or find it on a retry), tagged
  # with the package it came from
  statement {
    sid       = "Models"
    actions   = ["sagemaker:CreateModel", "sagemaker:DescribeModel", "sagemaker:AddTags"]
    resources = ["${local.sagemaker_arn_prefix}:model/${var.endpoint_name}-*"]
  }

  # Create the endpoint config (instance type, data capture) and read the
  # live one to see which version is deployed
  statement {
    sid       = "EndpointConfigs"
    actions   = ["sagemaker:CreateEndpointConfig", "sagemaker:DescribeEndpointConfig", "sagemaker:AddTags"]
    resources = ["${local.sagemaker_arn_prefix}:endpoint-config/${var.endpoint_name}-*"]
  }

  # Read the endpoint's state (does it exist, which config, InService?)
  statement {
    sid       = "ReadEndpoint"
    actions   = ["sagemaker:DescribeEndpoint"]
    resources = ["${local.sagemaker_arn_prefix}:endpoint/${var.endpoint_name}"]
  }

  # Create or update the endpoint. IAM checks both the endpoint and the
  # config being deployed; AddTags because the endpoint is created with tags.
  statement {
    sid     = "DeployEndpoint"
    actions = ["sagemaker:CreateEndpoint", "sagemaker:UpdateEndpoint", "sagemaker:AddTags"]
    resources = [
      "${local.sagemaker_arn_prefix}:endpoint/${var.endpoint_name}",
      "${local.sagemaker_arn_prefix}:endpoint-config/${var.endpoint_name}-*",
    ]
  }

  # CreateModel names the SageMaker execution role as the model's role,
  # which counts as passing it. Only that role, and only to SageMaker.
  statement {
    sid       = "PassExecutionRoleToSageMaker"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.sagemaker_execution.arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }

  # Its own logs. The log group is created by Terraform (with retention),
  # so no logs:CreateLogGroup.
  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.deploy_function_name}:*"]
  }
}

resource "aws_iam_role_policy" "deploy_lambda" {
  name   = "deploy-approved-models"
  role   = aws_iam_role.deploy_lambda.id
  policy = data.aws_iam_policy_document.deploy_lambda.json
}

# =============================================================================
# Drift monitor (stage 6b): Lambda role and Scheduler role
# =============================================================================
# Replaces SageMaker Model Monitor (closed to new customers). The Lambda reads
# captured requests and the baseline, writes a report and publishes metrics;
# EventBridge Scheduler invokes it hourly.

locals {
  drift_function_arn = "arn:aws:lambda:${var.aws_region}:${var.account_id}:function:${var.drift_function_name}"
}

data "aws_iam_policy_document" "drift_lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "drift_lambda" {
  name               = "${local.name_prefix}-drift-lambda"
  description        = "Hourly drift check on ${var.endpoint_name} captured requests"
  assume_role_policy = data.aws_iam_policy_document.drift_lambda_assume.json
}

data "aws_iam_policy_document" "drift_lambda" {
  # List the capture files of the window's hours and the baseline folder
  statement {
    sid       = "ListCapturesAndBaseline"
    actions   = ["s3:ListBucket"]
    resources = [var.artifacts_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["datacapture/${var.endpoint_name}/*", "monitoring/baseline/*"]
    }
  }

  # Read the captured requests (this endpoint's only) and the baselines
  statement {
    sid     = "ReadCapturesAndBaseline"
    actions = ["s3:GetObject"]
    resources = [
      "${var.artifacts_bucket_arn}/datacapture/${var.endpoint_name}/*",
      "${var.artifacts_bucket_arn}/monitoring/baseline/*",
    ]
  }

  # Write the JSON drift reports; nothing else is writable
  statement {
    sid       = "WriteReports"
    actions   = ["s3:PutObject"]
    resources = ["${var.artifacts_bucket_arn}/monitoring/reports/*"]
  }

  # Which version is deployed (to pick its baseline): the endpoint and its
  # configs, read-only. The model name in the config carries the version.
  statement {
    sid     = "ReadDeployedVersion"
    actions = ["sagemaker:DescribeEndpoint", "sagemaker:DescribeEndpointConfig"]
    resources = [
      "${local.sagemaker_arn_prefix}:endpoint/${var.endpoint_name}",
      "${local.sagemaker_arn_prefix}:endpoint-config/${var.endpoint_name}-*",
    ]
  }

  # Drift metrics, in our own namespace only (PutMetricData has no resource
  # ARNs; the namespace condition is how it is scoped)
  statement {
    sid       = "PublishDriftMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = [var.drift_metric_namespace]
    }
  }

  # Its own logs (group created by Terraform)
  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.drift_function_name}:*"]
  }
}

resource "aws_iam_role_policy" "drift_lambda" {
  name   = "drift-check"
  role   = aws_iam_role.drift_lambda.id
  policy = data.aws_iam_policy_document.drift_lambda.json
}

# EventBridge Scheduler assumes this role to invoke the drift Lambda, and
# can do nothing else
data "aws_iam_policy_document" "drift_scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "drift_scheduler" {
  name               = "${local.name_prefix}-drift-scheduler"
  description        = "EventBridge Scheduler: invoke the drift Lambda hourly"
  assume_role_policy = data.aws_iam_policy_document.drift_scheduler_assume.json
}

data "aws_iam_policy_document" "drift_scheduler" {
  statement {
    sid       = "InvokeDriftLambda"
    actions   = ["lambda:InvokeFunction"]
    resources = [local.drift_function_arn, "${local.drift_function_arn}:*"]
  }
}

resource "aws_iam_role_policy" "drift_scheduler" {
  name   = "invoke-drift-lambda"
  role   = aws_iam_role.drift_scheduler.id
  policy = data.aws_iam_policy_document.drift_scheduler.json
}

# =============================================================================
# Drift baseline Lambda
# =============================================================================
# Runs when the endpoint reaches InService: traces the served model to the
# pipeline run that trained it and builds that version's baseline
# (src/monitoring/baseline_lambda.py). Read-only on SageMaker; reads only
# training features; writes only baseline files.

data "aws_iam_policy_document" "baseline_lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "baseline_lambda" {
  name               = "${local.name_prefix}-drift-baseline-lambda"
  description        = "Builds the drift baseline for the version ${var.endpoint_name} serves"
  assume_role_policy = data.aws_iam_policy_document.baseline_lambda_assume.json
}

data "aws_iam_policy_document" "baseline_lambda" {
  # Which version is served, traced link by link, all read-only:
  #   endpoint -> its config -> model <endpoint>-v<N> -> model package (must be
  #   version N of our group; its ModelDataUrl names the pipeline run)
  statement {
    sid     = "TraceDeployedVersion"
    actions = ["sagemaker:DescribeEndpoint", "sagemaker:DescribeEndpointConfig", "sagemaker:DescribeModel", "sagemaker:DescribeModelPackage"]
    resources = [
      "${local.sagemaker_arn_prefix}:endpoint/${var.endpoint_name}",
      "${local.sagemaker_arn_prefix}:endpoint-config/${var.endpoint_name}-*",
      "${local.sagemaker_arn_prefix}:model/${var.endpoint_name}-*",
      "${local.sagemaker_arn_prefix}:model-package/${var.model_package_group_name}/*",
    ]
  }

  # The training and validation feature files of this pipeline's runs, and
  # nothing else in the bucket (not models, evaluations or captured
  # requests). IAM can't know which run is deployed, so the policy allows the
  # feature files of any execution of this pipeline; the code picks the run
  # from the deployed version's model package and reads only that one.
  statement {
    sid     = "ReadTrainingFeatures"
    actions = ["s3:GetObject"]
    resources = [
      "${var.artifacts_bucket_arn}/pipeline/${var.pipeline_name}/*/features/train/train.csv",
      "${var.artifacts_bucket_arn}/pipeline/${var.pipeline_name}/*/features/validation/validation.csv",
    ]
  }

  # "Does this version have a baseline already?" is a listing of its key
  # (idempotency). Only the baseline folder can be listed.
  statement {
    sid       = "ListBaselines"
    actions   = ["s3:ListBucket"]
    resources = [var.artifacts_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["monitoring/baseline/*"]
    }
  }

  # Write monitoring/baseline/v<N>/baseline.json; the only writable key
  # pattern. (Written with If-None-Match, so it never replaces an existing
  # baseline; s3:PutObject covers conditional writes.)
  statement {
    sid       = "WriteBaseline"
    actions   = ["s3:PutObject"]
    resources = ["${var.artifacts_bucket_arn}/monitoring/baseline/v*/baseline.json"]
  }

  # Its own logs (group created by Terraform, so no logs:CreateLogGroup)
  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.baseline_function_name}:*"]
  }
}

resource "aws_iam_role_policy" "baseline_lambda" {
  name   = "build-drift-baseline"
  role   = aws_iam_role.baseline_lambda.id
  policy = data.aws_iam_policy_document.baseline_lambda.json
}

# =============================================================================
# Model-quality checker: Lambda role and Scheduler role
# =============================================================================
# Joins captured predictions (with their inference IDs) to ground truth and
# compares the deployed version's live MAE with its evaluation MAE
# (src/monitoring/quality_lambda.py). Read-only except its reports and
# metrics.

locals {
  quality_function_arn = "arn:aws:lambda:${var.aws_region}:${var.account_id}:function:${var.quality_function_name}"
}

data "aws_iam_policy_document" "quality_lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "quality_lambda" {
  name               = "${local.name_prefix}-quality-lambda"
  description        = "Hourly model-quality check on ${var.endpoint_name}: predictions vs actual trips"
  assume_role_policy = data.aws_iam_policy_document.quality_lambda_assume.json
}

data "aws_iam_policy_document" "quality_lambda" {
  # Which version is served and its package (for the evaluation MAE),
  # traced endpoint -> config -> model -> package; all read-only
  statement {
    sid     = "TraceDeployedVersion"
    actions = ["sagemaker:DescribeEndpoint", "sagemaker:DescribeEndpointConfig", "sagemaker:DescribeModel", "sagemaker:DescribeModelPackage"]
    resources = [
      "${local.sagemaker_arn_prefix}:endpoint/${var.endpoint_name}",
      "${local.sagemaker_arn_prefix}:endpoint-config/${var.endpoint_name}-*",
      "${local.sagemaker_arn_prefix}:model/${var.endpoint_name}-*",
      "${local.sagemaker_arn_prefix}:model-package/${var.model_package_group_name}/*",
    ]
  }

  # List the capture files of the window's hours (this endpoint's only)
  statement {
    sid       = "ListCaptures"
    actions   = ["s3:ListBucket"]
    resources = [var.artifacts_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["datacapture/${var.endpoint_name}/*"]
    }
  }

  # Read: captured requests and responses, the ground truth files, and the
  # evaluation.json of this pipeline's runs (the deployed version's
  # evaluation MAE). Not models, features or the data bucket.
  statement {
    sid     = "ReadCapturesGroundTruthEvaluation"
    actions = ["s3:GetObject"]
    resources = [
      "${var.artifacts_bucket_arn}/datacapture/${var.endpoint_name}/*",
      "${var.artifacts_bucket_arn}/monitoring/ground_truth/*",
      "${var.artifacts_bucket_arn}/pipeline/${var.pipeline_name}/*/evaluation/evaluation.json",
    ]
  }

  # Write the JSON quality reports; nothing else is writable
  statement {
    sid       = "WriteReports"
    actions   = ["s3:PutObject"]
    resources = ["${var.artifacts_bucket_arn}/monitoring/quality/*"]
  }

  # Quality metrics, in its own namespace only (PutMetricData has no
  # resource ARNs; the namespace condition is how it is scoped)
  statement {
    sid       = "PublishQualityMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = [var.quality_metric_namespace]
    }
  }

  # Its own logs (group created by Terraform)
  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.quality_function_name}:*"]
  }
}

resource "aws_iam_role_policy" "quality_lambda" {
  name   = "quality-check"
  role   = aws_iam_role.quality_lambda.id
  policy = data.aws_iam_policy_document.quality_lambda.json
}

# EventBridge Scheduler assumes this role to invoke the quality Lambda, and
# can do nothing else
data "aws_iam_policy_document" "quality_scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "quality_scheduler" {
  name               = "${local.name_prefix}-quality-scheduler"
  description        = "EventBridge Scheduler: invoke the model-quality Lambda hourly"
  assume_role_policy = data.aws_iam_policy_document.quality_scheduler_assume.json
}

data "aws_iam_policy_document" "quality_scheduler" {
  statement {
    sid       = "InvokeQualityLambda"
    actions   = ["lambda:InvokeFunction"]
    resources = [local.quality_function_arn, "${local.quality_function_arn}:*"]
  }
}

resource "aws_iam_role_policy" "quality_scheduler" {
  name   = "invoke-quality-lambda"
  role   = aws_iam_role.quality_scheduler.id
  policy = data.aws_iam_policy_document.quality_scheduler.json
}

# =============================================================================
# Continuous training: router Lambda role and Step Functions flow role
# =============================================================================
# A month uploaded to raw/yellow/ -> router (checks it, starts one flow per
# month) -> flow (Glue for the months, then StartPipelineExecution). Neither
# can approve a model or touch the endpoint.

locals {
  ct_state_machine_arn = "arn:aws:states:${var.aws_region}:${var.account_id}:stateMachine:${var.ct_state_machine_name}"
  ct_execution_arns    = "arn:aws:states:${var.aws_region}:${var.account_id}:execution:${var.ct_state_machine_name}:*"
}

data "aws_iam_policy_document" "ct_router_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "ct_router" {
  name               = "${local.name_prefix}-ct-router"
  description        = "Continuous training: route new raw/yellow/ months to the flow"
  assume_role_policy = data.aws_iam_policy_document.ct_router_assume.json
}

data "aws_iam_policy_document" "ct_router" {
  # "Are the months this run needs in raw/ yet?" is a HEAD per month file.
  # HeadObject is authorized as GetObject; ListBucket on raw/yellow/ makes a
  # missing file a 404 rather than a 403. Nothing outside raw/yellow/.
  statement {
    sid       = "CheckRawMonths"
    actions   = ["s3:GetObject"]
    resources = ["${var.data_bucket_arn}/raw/yellow/*"]
  }

  statement {
    sid       = "ListRawMonths"
    actions   = ["s3:ListBucket"]
    resources = [var.data_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["raw/yellow/*"]
    }
  }

  # Start this flow, named after the month; DescribeExecution tells a
  # duplicate event (the month already has a flow) from a new one
  statement {
    sid       = "StartFlow"
    actions   = ["states:StartExecution"]
    resources = [local.ct_state_machine_arn]
  }

  statement {
    sid       = "SeeExistingFlows"
    actions   = ["states:DescribeExecution"]
    resources = [local.ct_execution_arns]
  }

  # Its own logs (group created by Terraform)
  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.ct_router_function_name}:*"]
  }
}

resource "aws_iam_role_policy" "ct_router" {
  name   = "route-new-months"
  role   = aws_iam_role.ct_router.id
  policy = data.aws_iam_policy_document.ct_router.json
}

data "aws_iam_policy_document" "ct_flow_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "ct_flow" {
  name               = "${local.name_prefix}-ct-flow"
  description        = "Continuous training flow: run the Glue job, start and watch the pipeline"
  assume_role_policy = data.aws_iam_policy_document.ct_flow_assume.json
}

data "aws_iam_policy_document" "ct_flow" {
  # glue:startJobRun.sync: start the job, poll its run, stop it if the
  # execution is stopped. The zone_hourly job only.
  statement {
    sid       = "RunGlueJob"
    actions   = ["glue:StartJobRun", "glue:GetJobRun", "glue:GetJobRuns", "glue:BatchStopJobRun"]
    resources = ["arn:aws:glue:${var.aws_region}:${var.account_id}:job/${var.glue_job_name}"]
  }

  # Start the project's pipeline (as the role it was upserted with; starting
  # passes no role) once no other execution is running, then read that
  # execution's status and steps
  statement {
    sid       = "StartPipeline"
    actions   = ["sagemaker:StartPipelineExecution", "sagemaker:ListPipelineExecutions"]
    resources = ["${local.sagemaker_arn_prefix}:pipeline/${var.pipeline_name}"]
  }

  statement {
    sid       = "WatchPipelineExecution"
    actions   = ["sagemaker:DescribePipelineExecution", "sagemaker:ListPipelineExecutionSteps"]
    resources = ["${local.sagemaker_arn_prefix}:pipeline/${var.pipeline_name}/execution/*"]
  }
}

resource "aws_iam_role_policy" "ct_flow" {
  name   = "process-and-train"
  role   = aws_iam_role.ct_flow.id
  policy = data.aws_iam_policy_document.ct_flow.json
}

# =============================================================================
# Glue job role
# =============================================================================

data "aws_iam_policy_document" "glue_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["glue.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_iam_role" "glue_job" {
  name               = "${local.name_prefix}-glue-job"
  description        = "Glue ETL jobs for ${var.project_name}: raw/ to processed/"
  assume_role_policy = data.aws_iam_policy_document.glue_assume.json
}

# The Glue service policy lets the job runtime use the Glue Data Catalog,
# describe its own job and network setup, and write /aws-glue/* logs. It is
# the managed policy AWS documents for Glue job roles; a hand-written copy
# would have to track every API the Glue runtime calls internally.
resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.glue_job.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

data "aws_iam_policy_document" "glue_job" {
  statement {
    sid       = "ListDataPrefixes"
    actions   = ["s3:ListBucket"]
    resources = [var.data_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["raw/", "raw/*", "processed/", "processed/*"]
    }
  }

  statement {
    sid       = "ReadRaw"
    actions   = ["s3:GetObject"]
    resources = ["${var.data_bucket_arn}/raw/*"]
  }

  # Glue downloads the job script from here at the start of each run
  statement {
    sid       = "ReadJobScripts"
    actions   = ["s3:GetObject"]
    resources = ["${var.artifacts_bucket_arn}/scripts/glue/*"]
  }

  # Get and Delete too, so a job can overwrite its own output partitions.
  # Dynamic partition overwrite deletes the old files of each month it
  # rewrites and moves new ones out of a staging folder; all of that happens
  # under processed/zone_hourly/, so processed/* covers every delete it does.
  statement {
    sid = "WriteProcessed"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
    ]
    resources = ["${var.data_bucket_arn}/processed/*"]
  }

  # S3 has no real folders. When Glue's S3 filesystem (EMRFS) writes to a
  # "folder", it creates an empty marker object named "<folder>_$folder$" next
  # to it, and deletes markers again once the folder has real content. Markers
  # inside processed/ (e.g. processed/zone_hourly_$folder$) are covered by
  # processed/* above; the one for processed/ itself sits at the bucket root
  # as "processed_$folder$", so it needs this exact key. Nothing else at the
  # root is writable.
  statement {
    sid       = "ProcessedFolderMarker"
    actions   = ["s3:PutObject", "s3:DeleteObject"]
    resources = ["${var.data_bucket_arn}/processed_$folder$"]
  }

  # Also granted by AWSGlueServiceRole; stated here so the role keeps its logs
  # if that attachment is ever replaced.
  statement {
    sid = "GlueLogs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    resources = [
      "arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws-glue/*",
      "arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws-glue/*:log-stream:*",
    ]
  }
}

resource "aws_iam_role_policy" "glue_job" {
  name   = "data-bucket-access"
  role   = aws_iam_role.glue_job.id
  policy = data.aws_iam_policy_document.glue_job.json
}

# =============================================================================
# GitHub Actions OIDC
# =============================================================================
# Chicken and egg: this provider and role are created BY this Terraform, so
# the first terraform apply in each new sandbox runs from the laptop with the
# sandbox credentials. After that, CI assumes the role with no stored keys.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
  # No thumbprint_list: AWS verifies the GitHub OIDC endpoint against its own
  # trusted root CAs, and the AWS provider treats the list as optional.
}

# Three roles, one per workflow, each trusted by exactly one GitHub
# environment of this repository:
#
#   role                        GitHub environment   workflow
#   <project>-github-actions    terraform-plan       terraform-plan.yml (read-only plan)
#   <project>-github-pipeline   pipeline             run-pipeline.yml   (upsert + start the pipeline)
#   <project>-github-apply      terraform-apply      terraform-apply.yml (apply)
#
# Why environments and not "pull_request" / "ref:refs/heads/main" subjects:
# the plan runs via workflow_run (after Terraform Checks), and a workflow_run
# job runs in the default branch's context, so its OIDC subject is
# repo:<repo>:ref:refs/heads/main, never :pull_request. A job that declares
# `environment: X` instead gets the subject repo:<repo>:environment:X, so each
# role can be tied to one workflow job. Restrict each environment to the main
# branch in GitHub (Settings > Environments > Deployment branches; see
# README): that is enforced by GitHub, so a workflow added on another branch
# can't use the environment, and with it the role.
#
# Subject format: this repository uses GitHub's immutable OIDC subject, which
# carries the owner and repository IDs next to the names:
#   repo:<owner>@<owner_id>/<repo>@<repo_id>:environment:<env>
# Matching it exactly (StringEquals, no wildcards) means a repository that
# later takes over the name, but not the IDs, is not trusted.
locals {
  github_environments = {
    plan     = "terraform-plan"
    pipeline = "pipeline"
    apply    = "terraform-apply"
  }
  github_owner          = split("/", var.github_repo)[0]
  github_repo_name      = split("/", var.github_repo)[1]
  github_subject_prefix = "repo:${local.github_owner}@${var.github_owner_id}/${local.github_repo_name}@${var.github_repo_id}"
}

data "aws_iam_policy_document" "github_assume" {
  for_each = local.github_environments

  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    # This repository (by name and ID), this one environment; nothing else
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["${local.github_subject_prefix}:environment:${each.value}"]
    }
  }
}

# Names have no environment suffix, so workflows can build the ARNs from the
# AWS_ACCOUNT_ID and PROJECT_NAME repo variables alone.
resource "aws_iam_role" "github_actions" {
  name               = "${var.project_name}-github-actions"
  description        = "terraform plan from GitHub Actions (${var.github_repo}, environment terraform-plan)"
  assume_role_policy = data.aws_iam_policy_document.github_assume["plan"].json
}

# What terraform plan needs: read state, take the lock, and refresh every
# resource this configuration manages. The read calls listed here are the
# ones Terraform actually made (CloudTrail, laptop plan/apply runs,
# 2026-11-29), each checked with the IAM policy simulator.
data "aws_iam_policy_document" "github_actions" {
  statement {
    sid       = "StateBucketList"
    actions   = ["s3:ListBucket"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}"]
  }

  statement {
    sid       = "StateRead"
    actions   = ["s3:GetObject"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}/*"]
  }

  # use_lockfile writes and deletes <key>.tflock during plan
  statement {
    sid       = "StateLock"
    actions   = ["s3:PutObject", "s3:DeleteObject"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}/*.tflock"]
  }

  statement {
    sid = "DescribeProjectBuckets"
    actions = [
      "s3:ListBucket",
      "s3:GetBucket*",
      "s3:GetAccelerateConfiguration",
      "s3:GetEncryptionConfiguration",
      "s3:GetLifecycleConfiguration",
      "s3:GetReplicationConfiguration",
      # AWS provider 6.x reads bucket tags with the newer S3 ListTagsForResource
      "s3:ListTagsForResource",
    ]
    resources = local.bucket_arns
  }

  # aws_s3_object refresh reads the uploaded Glue script's metadata and tags
  statement {
    sid       = "DescribeJobScripts"
    actions   = ["s3:GetObject", "s3:GetObjectTagging"]
    resources = ["${var.artifacts_bucket_arn}/scripts/glue/*"]
  }

  statement {
    sid       = "DescribeProjectGlueJobs"
    actions   = ["glue:GetJob", "glue:GetTags"]
    resources = ["arn:aws:glue:${var.aws_region}:${var.account_id}:job/${var.project_name}-*"]
  }

  # aws_sagemaker_model_package_group refresh
  statement {
    sid       = "DescribeProjectModelPackageGroups"
    actions   = ["sagemaker:DescribeModelPackageGroup", "sagemaker:ListTags"]
    resources = ["arn:aws:sagemaker:${var.aws_region}:${var.account_id}:model-package-group/${var.project_name}-*"]
  }

  # aws_sagemaker_mlflow_app refresh. App ARNs end in a generated ID
  # (mlflow-app/app-XXXX), not the name, so this cannot be narrowed to the
  # project's app by name; Describe and ListTags are read-only.
  statement {
    sid       = "DescribeMlflowApps"
    actions   = ["sagemaker:DescribeMlflowApp", "sagemaker:ListTags"]
    resources = ["arn:aws:sagemaker:${var.aws_region}:${var.account_id}:mlflow-app/*"]
  }

  # ---- stage 5: deployment resources (all read-only) ------------------------
  statement {
    sid = "DescribeDeployLambda"
    actions = [
      "lambda:GetFunction",
      "lambda:GetFunctionConfiguration",
      "lambda:GetFunctionCodeSigningConfig",
      "lambda:GetFunctionEventInvokeConfig",
      "lambda:GetPolicy",
      "lambda:ListVersionsByFunction",
      "lambda:ListTags",
    ]
    resources = ["arn:aws:lambda:${var.aws_region}:${var.account_id}:function:${var.project_name}-*"]
  }

  statement {
    sid       = "DescribeApprovalRule"
    actions   = ["events:DescribeRule", "events:ListTargetsByRule", "events:ListTagsForResource"]
    resources = ["arn:aws:events:${var.aws_region}:${var.account_id}:rule/${var.project_name}-*"]
  }

  statement {
    sid       = "DescribeAlertsTopic"
    actions   = ["sns:GetTopicAttributes", "sns:ListTagsForResource"]
    resources = ["arn:aws:sns:${var.aws_region}:${var.account_id}:${var.project_name}-*"]
  }

  # GetSubscriptionAttributes has no resource-level permissions (the
  # simulator denies it on the subscription ARN), so it needs "*". Read-only.
  statement {
    sid       = "DescribeSubscriptions"
    actions   = ["sns:GetSubscriptionAttributes"]
    resources = ["*"]
  }

  statement {
    sid       = "DescribeProjectAlarms"
    actions   = ["cloudwatch:DescribeAlarms", "cloudwatch:ListTagsForResource"]
    resources = ["arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${var.project_name}-*"]
  }

  statement {
    sid       = "DescribeLambdaLogGroups"
    actions   = ["logs:ListTagsForResource"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:/aws/lambda/${var.project_name}-*"]
  }

  # DescribeLogGroups is a list call: the simulator denies it on any log-group
  # ARN, so it needs "*". Read-only (names and settings, no log contents).
  statement {
    sid       = "ListLogGroups"
    actions   = ["logs:DescribeLogGroups"]
    resources = ["*"]
  }

  # ---- stage 6b: drift monitor schedule (the Lambda, roles, log group and
  # alarm are covered by the statements above) ----------------------------
  # Continuous-training flow (its Lambda, roles, rule, log group and alarms
  # are covered by the statements above)
  statement {
    sid       = "DescribeCtFlow"
    actions   = ["states:DescribeStateMachine", "states:ListTagsForResource"]
    resources = ["arn:aws:states:${var.aws_region}:${var.account_id}:stateMachine:${var.project_name}-*"]
  }

  statement {
    sid       = "DescribeDriftSchedule"
    actions   = ["scheduler:GetSchedule", "scheduler:ListTagsForResource"]
    resources = ["arn:aws:scheduler:${var.aws_region}:${var.account_id}:schedule/default/${var.project_name}-*"]
  }

  statement {
    sid = "DescribeProjectIam"
    actions = [
      "iam:GetRole",
      "iam:GetRolePolicy",
      "iam:ListRolePolicies",
      "iam:ListAttachedRolePolicies",
      "iam:GetOpenIDConnectProvider",
    ]
    resources = [
      "arn:aws:iam::${var.account_id}:role/${var.project_name}-*",
      aws_iam_openid_connect_provider.github.arn,
    ]
  }
}

resource "aws_iam_role_policy" "github_actions" {
  name   = "terraform-plan-readonly"
  role   = aws_iam_role.github_actions.id
  policy = data.aws_iam_policy_document.github_actions.json
}

# -----------------------------------------------------------------------------
# Pipeline role: run-pipeline.yml (continuous training)
# -----------------------------------------------------------------------------
# Exactly what scripts/run_pipeline.py does: read the Terraform outputs, upload
# the step code, create/update this one pipeline and start it, run as the
# SageMaker execution role. It can't approve or deploy anything: registered
# versions still wait for a human (PendingManualApproval).

resource "aws_iam_role" "github_pipeline" {
  name               = "${var.project_name}-github-pipeline"
  description        = "Upsert and start the SageMaker pipeline from GitHub Actions (${var.github_repo}, environment pipeline)"
  assume_role_policy = data.aws_iam_policy_document.github_assume["pipeline"].json
}

data "aws_iam_policy_document" "github_pipeline" {
  # terraform init + terraform output: list the state bucket, read the state
  # (read only: output takes no lock)
  statement {
    sid       = "ListState"
    actions   = ["s3:ListBucket"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}"]
  }

  statement {
    sid       = "ReadState"
    actions   = ["s3:GetObject"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}/*.tfstate"]
  }

  # Upload features.py / evaluate.py for the pipeline steps; nothing else is
  # writable
  statement {
    sid       = "UploadStepCode"
    actions   = ["s3:PutObject"]
    resources = ["${var.artifacts_bucket_arn}/pipeline/code/*"]
  }

  # Create or update (upsert) and start this one pipeline. Executions are
  # authorized on the pipeline's ARN. ListPipelineExecutions: run_pipeline.py
  # refuses to start while an execution is still running.
  statement {
    sid = "UpsertAndStartPipeline"
    actions = [
      "sagemaker:DescribePipeline",
      "sagemaker:CreatePipeline",
      "sagemaker:UpdatePipeline",
      "sagemaker:StartPipelineExecution",
      "sagemaker:ListPipelineExecutions",
      "sagemaker:AddTags",
      "sagemaker:ListTags",
    ]
    resources = ["${local.sagemaker_arn_prefix}:pipeline/${var.pipeline_name}"]
  }

  # run_pipeline.py checks the project's MLflow App is ready before starting
  # (ARN ends in a generated ID, so not narrowable by name). Read-only.
  statement {
    sid       = "CheckMlflowApp"
    actions   = ["sagemaker:DescribeMlflowApp"]
    resources = ["${local.sagemaker_arn_prefix}:mlflow-app/*"]
  }

  # The pipeline (and its jobs) run as the SageMaker execution role
  statement {
    sid       = "PassExecutionRole"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.sagemaker_execution.arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "github_pipeline" {
  name   = "run-pipeline"
  role   = aws_iam_role.github_pipeline.id
  policy = data.aws_iam_policy_document.github_pipeline.json
}

# -----------------------------------------------------------------------------
# Apply role: terraform-apply.yml (manual, typed "apply")
# -----------------------------------------------------------------------------
# Full control of THIS project's resources and nothing else: each statement is
# limited to the project's names (<project>-*, the two buckets, the GitHub
# OIDC provider). Plus the plan role's read access (attached below).
#
# Be clear about what that means: it can create and edit IAM roles named
# <project>-* and their inline policies, so it can give those roles more
# permissions; it is a powerful role by nature (Terraform manages IAM). What
# keeps it safe: it is only trusted by the terraform-apply environment
# (restrict it to main and add required reviewers in GitHub), the workflow
# only runs on a typed "apply", it applies the plan it just printed, and the
# only managed policy it may attach is AWSGlueServiceRole.
#
# The first apply in each new sandbox still runs from the laptop: this role
# (and the OIDC provider) are created by that apply.

resource "aws_iam_role" "github_apply" {
  name               = "${var.project_name}-github-apply"
  description        = "terraform apply from GitHub Actions (${var.github_repo}, environment terraform-apply)"
  assume_role_policy = data.aws_iam_policy_document.github_assume["apply"].json
}

locals {
  logs_arn_prefix = "arn:aws:logs:${var.aws_region}:${var.account_id}"
}

data "aws_iam_policy_document" "github_apply" {
  # State: read, write, lock
  statement {
    sid       = "TerraformState"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}/*"]
  }

  # The state bucket also matches <project>-*; it must never be deleted or
  # opened up by an apply
  statement {
    sid       = "ProtectStateBucket"
    effect    = "Deny"
    actions   = ["s3:DeleteBucket", "s3:PutBucketPolicy", "s3:DeleteBucketPolicy", "s3:PutBucketPublicAccessBlock"]
    resources = ["arn:aws:s3:::${var.state_bucket_name}"]
  }

  # The data and artifacts buckets: create, configure (versioning,
  # encryption, public access block, tags), delete
  statement {
    sid       = "ManageProjectBuckets"
    actions   = ["s3:*"]
    resources = local.bucket_arns
  }

  # The Glue job script Terraform uploads
  statement {
    sid       = "ManageGlueScript"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:GetObjectTagging", "s3:PutObjectTagging"]
    resources = ["${var.artifacts_bucket_arn}/scripts/glue/*"]
  }

  # IAM roles named <project>-* and their inline policies
  statement {
    sid = "ManageProjectRoles"
    actions = [
      "iam:CreateRole", "iam:DeleteRole", "iam:GetRole", "iam:UpdateRole", "iam:UpdateRoleDescription",
      "iam:UpdateAssumeRolePolicy", "iam:TagRole", "iam:UntagRole", "iam:ListRoleTags",
      "iam:PutRolePolicy", "iam:DeleteRolePolicy", "iam:GetRolePolicy", "iam:ListRolePolicies",
      "iam:ListAttachedRolePolicies", "iam:ListInstanceProfilesForRole",
    ]
    resources = ["arn:aws:iam::${var.account_id}:role/${var.project_name}-*"]
  }

  # The only managed policy any project role uses (the Glue job role)
  statement {
    sid       = "AttachGlueServicePolicyOnly"
    actions   = ["iam:AttachRolePolicy", "iam:DetachRolePolicy"]
    resources = ["arn:aws:iam::${var.account_id}:role/${var.project_name}-*"]

    condition {
      test     = "ArnEquals"
      variable = "iam:PolicyARN"
      values   = ["arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"]
    }
  }

  statement {
    sid = "ManageGithubOidcProvider"
    actions = [
      "iam:CreateOpenIDConnectProvider", "iam:DeleteOpenIDConnectProvider", "iam:GetOpenIDConnectProvider",
      "iam:UpdateOpenIDConnectProviderThumbprint", "iam:AddClientIDToOpenIDConnectProvider",
      "iam:RemoveClientIDFromOpenIDConnectProvider", "iam:TagOpenIDConnectProvider", "iam:UntagOpenIDConnectProvider",
    ]
    resources = [aws_iam_openid_connect_provider.github.arn]
  }

  # Lambdas, Glue, SageMaker (MLflow App), Scheduler and Step Functions run
  # as project roles;
  # attaching a role to them counts as passing it
  statement {
    sid       = "PassProjectRolesToServices"
    actions   = ["iam:PassRole"]
    resources = ["arn:aws:iam::${var.account_id}:role/${var.project_name}-*"]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["lambda.amazonaws.com", "glue.amazonaws.com", "sagemaker.amazonaws.com", "scheduler.amazonaws.com", "states.amazonaws.com"]
    }
  }

  statement {
    sid       = "ManageGlueJob"
    actions   = ["glue:CreateJob", "glue:UpdateJob", "glue:DeleteJob", "glue:GetJob", "glue:TagResource", "glue:UntagResource", "glue:GetTags"]
    resources = ["arn:aws:glue:${var.aws_region}:${var.account_id}:job/${var.project_name}-*"]
  }

  statement {
    sid = "ManageModelPackageGroup"
    actions = [
      "sagemaker:CreateModelPackageGroup", "sagemaker:DeleteModelPackageGroup", "sagemaker:DescribeModelPackageGroup",
      "sagemaker:AddTags", "sagemaker:DeleteTags", "sagemaker:ListTags",
    ]
    resources = ["${local.sagemaker_arn_prefix}:model-package-group/${var.project_name}-*"]
  }

  # MLflow App ARNs end in a generated ID, so they can't be matched by name.
  # Mutating calls are limited by the Project tag Terraform puts on
  # everything instead, so apps left in a recycled sandbox by someone else
  # can't be changed or deleted.
  statement {
    sid       = "CreateProjectMlflowApp"
    actions   = ["sagemaker:CreateMlflowApp", "sagemaker:AddTags"]
    resources = ["${local.sagemaker_arn_prefix}:mlflow-app/*"]

    condition {
      test     = "StringEquals"
      variable = "aws:RequestTag/Project"
      values   = [var.project_name]
    }
  }

  statement {
    sid       = "ManageProjectMlflowApp"
    actions   = ["sagemaker:UpdateMlflowApp", "sagemaker:DeleteMlflowApp", "sagemaker:AddTags", "sagemaker:DeleteTags"]
    resources = ["${local.sagemaker_arn_prefix}:mlflow-app/*"]

    condition {
      test     = "StringEquals"
      variable = "aws:ResourceTag/Project"
      values   = [var.project_name]
    }
  }

  statement {
    sid = "ManageCtFlow"
    actions = [
      "states:CreateStateMachine", "states:UpdateStateMachine", "states:DeleteStateMachine",
      "states:DescribeStateMachine", "states:ListStateMachineVersions", "states:TagResource",
      "states:UntagResource", "states:ListTagsForResource", "states:ValidateStateMachineDefinition",
    ]
    resources = ["arn:aws:states:${var.aws_region}:${var.account_id}:stateMachine:${var.project_name}-*"]
  }

  statement {
    sid       = "ManageProjectLambdas"
    actions   = ["lambda:*"]
    resources = ["arn:aws:lambda:${var.aws_region}:${var.account_id}:function:${var.project_name}-*"]
  }

  # The quality Lambda uses the AWS-managed "AWS SDK for pandas" layer
  # (numpy for evaluate.py's metrics); attaching a layer version to a
  # function needs GetLayerVersion on it. That layer only, read-only.
  statement {
    sid       = "UseManagedPandasLayer"
    actions   = ["lambda:GetLayerVersion"]
    resources = [var.pandas_layer_arn]
  }

  statement {
    sid       = "ManageProjectRules"
    actions   = ["events:*"]
    resources = ["arn:aws:events:${var.aws_region}:${var.account_id}:rule/${var.project_name}-*"]
  }

  statement {
    sid       = "ManageProjectSchedules"
    actions   = ["scheduler:*"]
    resources = ["arn:aws:scheduler:${var.aws_region}:${var.account_id}:schedule/default/${var.project_name}-*"]
  }

  statement {
    sid       = "ManageAlertsTopic"
    actions   = ["sns:*"]
    resources = ["arn:aws:sns:${var.aws_region}:${var.account_id}:${var.project_name}-*"]
  }

  # Subscription calls without resource-level permissions (email changes
  # replace the subscription)
  statement {
    sid       = "ManageSubscriptions"
    actions   = ["sns:GetSubscriptionAttributes", "sns:SetSubscriptionAttributes", "sns:Unsubscribe"]
    resources = ["*"]
  }

  statement {
    sid       = "ManageProjectAlarms"
    actions   = ["cloudwatch:PutMetricAlarm", "cloudwatch:DeleteAlarms", "cloudwatch:DescribeAlarms", "cloudwatch:TagResource", "cloudwatch:UntagResource", "cloudwatch:ListTagsForResource"]
    resources = ["arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${var.project_name}-*"]
  }

  statement {
    sid = "ManageProjectLogGroups"
    actions = [
      "logs:CreateLogGroup", "logs:DeleteLogGroup", "logs:PutRetentionPolicy", "logs:DeleteRetentionPolicy",
      "logs:TagResource", "logs:UntagResource", "logs:ListTagsForResource", "logs:TagLogGroup", "logs:UntagLogGroup",
    ]
    resources = ["${local.logs_arn_prefix}:log-group:/aws/lambda/${var.project_name}-*"]
  }
}

resource "aws_iam_role_policy" "github_apply" {
  name   = "terraform-apply"
  role   = aws_iam_role.github_apply.id
  policy = data.aws_iam_policy_document.github_apply.json
}

# Applying starts with a refresh: the same read access as the plan role
resource "aws_iam_role_policy" "github_apply_read" {
  name   = "terraform-plan-readonly"
  role   = aws_iam_role.github_apply.id
  policy = data.aws_iam_policy_document.github_actions.json
}
