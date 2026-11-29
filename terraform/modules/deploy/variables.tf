variable "project_name" {
  description = "Project name, used in the alerts topic name"
  type        = string
}

variable "environment" {
  description = "Environment name (e.g. dev)"
  type        = string
}

variable "function_name" {
  description = "Name of the deployment Lambda (<project>-<env>-deploy-endpoint)"
  type        = string
}

variable "lambda_role_arn" {
  description = "IAM role the deployment Lambda runs as"
  type        = string
}

variable "lambda_source_path" {
  description = "Local path to src/deploy/deploy_endpoint.py"
  type        = string
}

variable "endpoint_name" {
  description = "SageMaker endpoint the Lambda creates or updates (<project>-<env>-zone-demand)"
  type        = string
}

variable "model_package_group_name" {
  description = "Model package group whose approved versions are deployed"
  type        = string
}

variable "sagemaker_execution_role_arn" {
  description = "Execution role for the SageMaker models the Lambda creates"
  type        = string
}

variable "data_capture_s3_uri" {
  description = "S3 URI where the endpoint captures requests and responses"
  type        = string
}

variable "instance_type" {
  description = "Endpoint instance type"
  type        = string
  default     = "ml.m5.large"
}

variable "alert_email" {
  description = "Email address subscribed to the alerts topic"
  type        = string
}
