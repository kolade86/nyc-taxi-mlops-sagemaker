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
