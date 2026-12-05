variable "function_name" {
  description = "Name of the drift-check Lambda (<project>-<env>-drift-check)"
  type        = string
}

variable "lambda_role_arn" {
  description = "IAM role the drift Lambda runs as"
  type        = string
}

variable "scheduler_role_arn" {
  description = "IAM role EventBridge Scheduler uses to invoke the Lambda"
  type        = string
}

variable "source_dir" {
  description = "Local path to src/monitoring (drift.py, drift_lambda.py)"
  type        = string
}

variable "endpoint_name" {
  description = "Endpoint whose captured requests are checked (created by the deployment Lambda)"
  type        = string
}

variable "artifacts_bucket_name" {
  description = "Bucket with datacapture/, monitoring/baseline/ and monitoring/reports/"
  type        = string
}

variable "metric_namespace" {
  description = "Custom CloudWatch namespace for the drift metrics"
  type        = string
}

variable "alerts_topic_arn" {
  description = "SNS topic the drift alarm notifies (the stage 5 alerts topic)"
  type        = string
}

variable "baseline_function_name" {
  description = "Name of the drift-baseline Lambda (<project>-<env>-drift-baseline)"
  type        = string
}

variable "baseline_lambda_role_arn" {
  description = "IAM role the drift-baseline Lambda runs as"
  type        = string
}

variable "model_package_group_name" {
  description = "Model package group the deployed versions come from (the baseline Lambda checks the served model belongs to it)"
  type        = string
}

variable "drift_threshold" {
  description = "Drift distance at which a feature counts as drifted (Model Monitor's default comparison_threshold)"
  type        = number
  default     = 0.1
}

variable "min_rows" {
  description = "Fewest captured rows in a window worth checking; fewer and the check is skipped (see docs/monitoring.md)"
  type        = number
  default     = 500
}

variable "schedule_expression" {
  description = "When the drift check runs (UTC)"
  type        = string
  default     = "cron(5 * * * ? *)"
}
