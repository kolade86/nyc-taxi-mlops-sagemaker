variable "router_function_name" {
  description = "Name of the continuous-training router Lambda (<project>-<env>-ct-router)"
  type        = string
}

variable "router_role_arn" {
  description = "IAM role the router Lambda runs as"
  type        = string
}

variable "state_machine_name" {
  description = "Name of the continuous-training Step Functions flow (<project>-<env>-ct-flow)"
  type        = string
}

variable "flow_role_arn" {
  description = "IAM role the Step Functions flow runs as"
  type        = string
}

variable "source_dir" {
  description = "Local path to src/ct (months.py, ct_router.py)"
  type        = string
}

variable "ct_config_json" {
  description = "Month list and rule for the router: {train_months, months: {YYYY-MM: {role, s3_key, size_bytes}}}, rendered from config/data.yaml and config/data-manifest.json"
  type        = string
}

variable "data_bucket_name" {
  description = "Data bucket whose raw/yellow/ uploads start continuous training"
  type        = string
}

variable "glue_job_name" {
  description = "The zone_hourly Glue job the flow runs"
  type        = string
}

variable "pipeline_name" {
  description = "The SageMaker pipeline the flow starts"
  type        = string
}

variable "alerts_topic_arn" {
  description = "SNS topic the failure alarms notify"
  type        = string
}
