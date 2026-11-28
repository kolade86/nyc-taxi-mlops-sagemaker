variable "project_name" {
  description = "Project name, used as the job name prefix"
  type        = string
}

variable "environment" {
  description = "Environment name (e.g. dev)"
  type        = string
}

variable "data_bucket_name" {
  description = "Data bucket: the job reads raw/yellow/ and writes processed/zone_hourly/"
  type        = string
}

variable "artifacts_bucket_name" {
  description = "Artifacts bucket: the job script is uploaded under scripts/glue/"
  type        = string
}

variable "glue_role_arn" {
  description = "IAM role the Glue job runs as"
  type        = string
}

variable "zone_hourly_script_path" {
  description = "Local path to src/glue/zone_hourly.py"
  type        = string
}

variable "months" {
  description = "Months the job processes by default, as YYYY-MM strings (from config/data.yaml)"
  type        = list(string)

  validation {
    condition     = length(var.months) > 0 && alltrue([for m in var.months : can(regex("^[0-9]{4}-[0-9]{2}$", m))])
    error_message = "months must be a non-empty list of YYYY-MM strings."
  }
}
