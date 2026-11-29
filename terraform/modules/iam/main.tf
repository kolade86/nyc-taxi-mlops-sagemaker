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

data "aws_iam_policy_document" "github_assume" {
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

    # Only pull requests and the main branch of this one repository: no other
    # branches, tags or environments.
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values = [
        "repo:${var.github_repo}:pull_request",
        "repo:${var.github_repo}:ref:refs/heads/main",
      ]
    }
  }
}

# Name has no environment suffix, so workflows can build the ARN from the
# AWS_ACCOUNT_ID and PROJECT_NAME repo variables alone.
resource "aws_iam_role" "github_actions" {
  name               = "${var.project_name}-github-actions"
  description        = "Assumed by GitHub Actions in ${var.github_repo} via OIDC"
  assume_role_policy = data.aws_iam_policy_document.github_assume.json
}

# For now only what terraform plan needs: read state, take the lock, and
# refresh (describe) the resources this configuration manages.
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

  # Topic and its subscriptions (subscription ARNs are <topic ARN>:<id>)
  statement {
    sid       = "DescribeAlertsTopic"
    actions   = ["sns:GetTopicAttributes", "sns:GetSubscriptionAttributes", "sns:ListTagsForResource"]
    resources = ["arn:aws:sns:${var.aws_region}:${var.account_id}:${var.project_name}-*"]
  }

  statement {
    sid       = "DescribeProjectAlarms"
    actions   = ["cloudwatch:DescribeAlarms", "cloudwatch:ListTagsForResource"]
    resources = ["arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${var.project_name}-*"]
  }

  # DescribeLogGroups is a list call; it cannot be narrowed below log-group:*
  statement {
    sid       = "DescribeLambdaLogGroups"
    actions   = ["logs:DescribeLogGroups", "logs:ListTagsForResource"]
    resources = ["arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:*"]
  }

  # ---- stage 6b: drift monitor schedule (the Lambda, roles, log group and
  # alarm are covered by the statements above) ----------------------------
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
