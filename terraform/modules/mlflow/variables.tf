variable "name" {
  description = "Name of the MLflow App (<project>-<env>-mlflow)"
  type        = string
}

variable "artifact_store_uri" {
  description = "S3 URI where the app stores run artifacts"
  type        = string
}

variable "role_arn" {
  description = "IAM role the MLflow App uses to read and write its artifact store"
  type        = string
}
