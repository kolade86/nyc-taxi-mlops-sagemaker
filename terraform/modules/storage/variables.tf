variable "project_name" {
  description = "Project name, used as the bucket name prefix"
  type        = string
}

variable "environment" {
  description = "Environment name (e.g. dev)"
  type        = string
}

variable "account_id" {
  description = "AWS account ID, included in bucket names so each sandbox account gets unique names"
  type        = string
}
