variable "project_name" {
  description = "Project name, used as the prefix of every resource name. Must match the PROJECT_NAME repo variable and bootstrap-backend.sh."
  type        = string
  default     = "nyc-taxi-mlops"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,30}$", var.project_name))
    error_message = "project_name must be 2-31 characters of lowercase letters, digits and hyphens (it goes into S3 bucket names)."
  }
}

variable "aws_region" {
  description = "AWS region to deploy into. Must match the AWS_REGION repo variable."
  type        = string
  default     = "us-east-1"
}

variable "github_repo" {
  description = "GitHub repository (owner/name) whose workflows may assume the CI role"
  type        = string
  default     = "kolade86/nyc-taxi-mlops-sagemaker"
}

variable "create_mlflow_app" {
  description = "Create the project's MLflow App (<project>-dev-mlflow). Set false if creation fails in a sandbox; then run the pipeline with --no-mlflow, or with --mlflow-arn plus mlflow_fallback_app_arn."
  type        = bool
  default     = true
}

variable "mlflow_fallback_app_arn" {
  description = "ARN of another MLflow App the pipeline role may log to, for when you pass the same ARN to run_pipeline.py --mlflow-arn. Never picked automatically. Empty = none."
  type        = string
  default     = ""

  validation {
    condition     = var.mlflow_fallback_app_arn == "" || can(regex("^arn:aws:sagemaker:[a-z0-9-]+:[0-9]{12}:mlflow-app/", var.mlflow_fallback_app_arn))
    error_message = "mlflow_fallback_app_arn must be empty or an MLflow App ARN (arn:aws:sagemaker:<region>:<account>:mlflow-app/...)."
  }
}

variable "alert_email" {
  description = "Email address for alerts (deployment failures, feature drift). No default: set it in terraform.tfvars (Git-ignored) locally, and as the ALERT_EMAIL repo secret for the CI plan/apply workflows. AWS emails a confirmation link first."
  type        = string
  # Kept out of plan output, and so out of the CI job summaries
  sensitive = true

  validation {
    condition     = can(regex("^[^@ ]+@[^@ ]+[.][^@ ]+$", var.alert_email))
    error_message = "alert_email must be an email address."
  }
}
