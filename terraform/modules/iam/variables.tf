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
  description = "GitHub repository (owner/name) trusted by the CI role"
  type        = string
}

variable "model_package_group_name" {
  description = "Model package group the SageMaker pipeline registers models into"
  type        = string
}
