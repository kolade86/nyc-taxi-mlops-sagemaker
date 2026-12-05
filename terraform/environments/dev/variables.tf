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
  description = "GitHub repository (owner/name) whose workflows may assume the CI roles"
  type        = string
  default     = "kolade86/nyc-taxi-mlops-sagemaker"
}

# GitHub OIDC tokens for this repository carry an *immutable* subject that
# includes the owner and repository IDs:
#   repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300:environment:<env>
# (repositories created after 15 July 2026 use this format by default; see
# GitHub's OIDC reference, "Immutable subject claims"). Where the IDs come from:
#   gh api repos/kolade86/nyc-taxi-mlops-sagemaker --jq '.owner.id, .id'
#   gh api repos/kolade86/nyc-taxi-mlops-sagemaker/actions/oidc/customization/sub --jq .sub_claim_prefix
# Why IDs are safer than names: a name can be given up and taken by someone
# else (rename, delete and re-create, account recycling), and a trust policy
# that matches only names would then trust *their* workflows. IDs are never
# reassigned, so the roles trust this repository and nothing that later
# borrows its name.
variable "github_owner_id" {
  description = "Numeric ID of the GitHub repository owner (immutable OIDC subject)"
  type        = string
  default     = "89594848"

  validation {
    condition     = can(regex("^[0-9]+$", var.github_owner_id))
    error_message = "github_owner_id must be the numeric owner ID."
  }
}

variable "github_repo_id" {
  description = "Numeric ID of the GitHub repository (immutable OIDC subject)"
  type        = string
  default     = "1475998300"

  validation {
    condition     = can(regex("^[0-9]+$", var.github_repo_id))
    error_message = "github_repo_id must be the numeric repository ID."
  }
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

variable "pandas_layer_version" {
  description = "Version of the AWS-managed AWSSDKPandas-Python312 layer (32 = AWS SDK for pandas 3.18.0 in us-east-1; versions can differ by region, see https://aws-sdk-pandas.readthedocs.io/en/stable/layers.html)"
  type        = number
  default     = 32
}
