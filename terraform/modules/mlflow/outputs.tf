output "app_arn" {
  description = "ARN of the MLflow App; also its MLflow tracking URI"
  value       = aws_sagemaker_mlflow_app.this.arn
}

output "app_name" {
  description = "Name of the MLflow App"
  value       = aws_sagemaker_mlflow_app.this.name
}
