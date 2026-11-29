output "sagemaker_execution_role_arn" {
  description = "ARN of the SageMaker execution role"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "glue_job_role_arn" {
  description = "ARN of the Glue job role"
  value       = aws_iam_role.glue_job.arn
}

output "github_actions_role_arn" {
  description = "ARN of the role GitHub Actions assumes via OIDC"
  value       = aws_iam_role.github_actions.arn
}

output "github_oidc_provider_arn" {
  description = "ARN of the GitHub OIDC identity provider"
  value       = aws_iam_openid_connect_provider.github.arn
}

output "mlflow_app_role_arn" {
  description = "ARN of the role the MLflow App uses for its artifact store"
  value       = aws_iam_role.mlflow_app.arn
}

output "deploy_lambda_role_arn" {
  description = "ARN of the role the deployment Lambda runs as"
  value       = aws_iam_role.deploy_lambda.arn
}

output "drift_lambda_role_arn" {
  description = "ARN of the role the drift-check Lambda runs as"
  value       = aws_iam_role.drift_lambda.arn
}

output "drift_scheduler_role_arn" {
  description = "ARN of the role EventBridge Scheduler uses to invoke the drift Lambda"
  value       = aws_iam_role.drift_scheduler.arn
}
