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

variable "quality_function_name" {
  description = "Name of the model-quality Lambda (<project>-<env>-quality-check)"
  type        = string
}

variable "quality_lambda_role_arn" {
  description = "IAM role the model-quality Lambda runs as"
  type        = string
}

variable "quality_scheduler_role_arn" {
  description = "IAM role EventBridge Scheduler uses to invoke the quality Lambda"
  type        = string
}

variable "quality_metric_namespace" {
  description = "Custom CloudWatch namespace for the model-quality metrics"
  type        = string
}

variable "evaluate_source_path" {
  description = "Local path to src/pipeline/evaluate.py (its metric functions are reused)"
  type        = string
}

variable "pandas_layer_arn" {
  description = "AWS-managed AWS SDK for pandas layer version (numpy for evaluate.py)"
  type        = string
}

variable "min_matched_rows" {
  description = "Fewest matched rows worth scoring; fewer and the check is skipped (measured, see docs/monitoring.md)"
  type        = number
  default     = 2000
}

variable "mae_ratio_threshold" {
  description = "Alarm when live MAE / evaluation MAE exceeds this (measured, see docs/monitoring.md)"
  type        = number
  default     = 1.25
}

variable "ground_truth_delay_hours" {
  description = "How far back the scheduled window is shifted so actuals exist (0 for the historical demo months)"
  type        = number
  default     = 0
}

variable "quality_schedule_expression" {
  description = "When the model-quality check runs (UTC)"
  type        = string
  default     = "cron(10 * * * ? *)"
}
