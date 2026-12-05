variable "project_name" {
  description = "Project name, used as the role name prefix"
  type        = string
}

variable "environment" {
  description = "Environment name (e.g. dev)"
  type        = string
}

variable "aws_region" {
  description = "AWS region, used to scope log group and ECR ARNs"
  type        = string
}

variable "account_id" {
  description = "AWS account ID (from aws_caller_identity, never hardcoded)"
  type        = string
}

variable "data_bucket_arn" {
  description = "ARN of the data bucket (raw/, processed/)"
  type        = string
}

variable "artifacts_bucket_arn" {
  description = "ARN of the artifacts bucket"
  type        = string
}

variable "state_bucket_name" {
  description = "Name of the Terraform state bucket created by bootstrap-backend.sh"
  type        = string
}

variable "github_repo" {
  description = "GitHub repository (owner/name) trusted by the CI roles"
  type        = string

  validation {
    condition     = can(regex("^[^/]+/[^/]+$", var.github_repo))
    error_message = "github_repo must be owner/name."
  }
}

variable "github_owner_id" {
  description = "Numeric ID of the repository owner; part of the immutable OIDC subject"
  type        = string
}

variable "github_repo_id" {
  description = "Numeric ID of the repository; part of the immutable OIDC subject"
  type        = string
}

variable "model_package_group_name" {
  description = "Model package group the SageMaker pipeline registers models into"
  type        = string
}

variable "mlflow_enabled" {
  description = "Give the SageMaker execution role MLflow App access (known at plan time, unlike the app ARN)"
  type        = bool
  default     = true
}

variable "mlflow_app_arns" {
  description = "MLflow App ARNs the SageMaker execution role may log to: the project's app and, if set, one app chosen explicitly"
  type        = list(string)
  default     = []
}

variable "endpoint_name" {
  description = "SageMaker endpoint the deployment Lambda manages; models and configs are named <endpoint>-..."
  type        = string
}

variable "deploy_function_name" {
  description = "Name of the deployment Lambda (for its log group ARN)"
  type        = string
}

variable "drift_function_name" {
  description = "Name of the drift-check Lambda (for its log group and the Scheduler's invoke permission)"
  type        = string
}

variable "baseline_function_name" {
  description = "Name of the drift-baseline Lambda (for its log group ARN)"
  type        = string
}

variable "quality_function_name" {
  description = "Name of the model-quality Lambda (for its log group and the Scheduler's invoke permission)"
  type        = string
}

variable "quality_metric_namespace" {
  description = "CloudWatch namespace the quality Lambda may publish to (and only that one)"
  type        = string
}

variable "pandas_layer_arn" {
  description = "AWS-managed AWS SDK for pandas layer version the quality Lambda uses (the apply role may read it)"
  type        = string
}

variable "ct_router_function_name" {
  description = "Name of the continuous-training router Lambda (for its log group ARN)"
  type        = string
}

variable "ct_state_machine_name" {
  description = "Name of the continuous-training Step Functions flow"
  type        = string
}

variable "glue_job_name" {
  description = "The zone_hourly Glue job (the continuous-training flow runs it)"
  type        = string
}

variable "drift_metric_namespace" {
  description = "CloudWatch namespace the drift Lambda may publish to (and only that one)"
  type        = string
}

variable "pipeline_name" {
  description = "SageMaker pipeline the CI pipeline role may upsert and start"
  type        = string
}
