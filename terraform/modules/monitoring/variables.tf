variable "endpoint_name" {
  description = "Endpoint being monitored (created by the deployment Lambda)"
  type        = string
}

variable "schedule_names" {
  description = "Monitoring schedules created by scripts/setup_monitoring.py, by role (hourly, one-time)"
  type        = map(string)
}

variable "alerts_topic_arn" {
  description = "SNS topic the alarm notifies (the stage 5 alerts topic)"
  type        = string
}

variable "drift_threshold" {
  description = "Alarm when any feature's drift distance reaches this (Model Monitor's default comparison_threshold)"
  type        = number
  default     = 0.1
}

variable "feature_columns" {
  description = "Column names Model Monitor gives the headerless features, in training order"
  type        = list(string)
  default     = ["_c0", "_c1", "_c2", "_c3", "_c4", "_c5", "_c6"]

  validation {
    condition     = length(var.feature_columns) > 0 && length(var.feature_columns) <= 9
    error_message = "1-9 feature columns (an alarm takes at most 10 metric queries: the features plus the MAX)."
  }
}

variable "metric_namespace" {
  description = "Namespace Model Monitor publishes data-quality metrics to for real-time endpoints"
  type        = string
  default     = "/aws/sagemaker/Endpoints/data-metric"
}

variable "period_seconds" {
  description = "Alarm period; schedules run at most hourly"
  type        = number
  default     = 3600
}
