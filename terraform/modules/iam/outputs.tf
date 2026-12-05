output "sagemaker_execution_role_arn" {
  description = "ARN of the SageMaker execution role"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "glue_job_role_arn" {
  description = "ARN of the Glue job role"
  value       = aws_iam_role.glue_job.arn
}

output "github_actions_role_arn" {
  description = "Role terraform-plan.yml assumes via OIDC (GitHub environment terraform-plan)"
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

output "baseline_lambda_role_arn" {
  description = "ARN of the role the drift-baseline Lambda runs as"
  value       = aws_iam_role.baseline_lambda.arn
}

output "quality_lambda_role_arn" {
  description = "ARN of the role the model-quality Lambda runs as"
  value       = aws_iam_role.quality_lambda.arn
}

output "quality_scheduler_role_arn" {
  description = "ARN of the role EventBridge Scheduler uses to invoke the quality Lambda"
  value       = aws_iam_role.quality_scheduler.arn
}

output "ct_router_role_arn" {
  description = "ARN of the role the continuous-training router Lambda runs as"
  value       = aws_iam_role.ct_router.arn
}

output "ct_flow_role_arn" {
  description = "ARN of the role the continuous-training Step Functions flow runs as"
  value       = aws_iam_role.ct_flow.arn
}

output "drift_lambda_role_arn" {
  description = "ARN of the role the drift-check Lambda runs as"
  value       = aws_iam_role.drift_lambda.arn
}

output "drift_scheduler_role_arn" {
  description = "ARN of the role EventBridge Scheduler uses to invoke the drift Lambda"
  value       = aws_iam_role.drift_scheduler.arn
}

output "github_pipeline_role_arn" {
  description = "Role run-pipeline.yml assumes (GitHub environment pipeline)"
  value       = aws_iam_role.github_pipeline.arn
}

output "github_apply_role_arn" {
  description = "Role terraform-apply.yml assumes (GitHub environment terraform-apply)"
  value       = aws_iam_role.github_apply.arn
}

output "github_oidc_subjects" {
  description = "Exact OIDC subjects each CI role trusts (immutable format with owner and repo IDs)"
  value       = { for k, env in local.github_environments : k => "${local.github_subject_prefix}:environment:${env}" }
}
