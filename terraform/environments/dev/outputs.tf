output "account_id" {
  description = "AWS account this state belongs to (set it as the AWS_ACCOUNT_ID repo variable)"
  value       = local.account_id
}

output "data_bucket_name" {
  description = "Data bucket (raw/ and processed/ prefixes)"
  value       = module.storage.data_bucket_name
}

output "artifacts_bucket_name" {
  description = "Artifacts bucket (models, pipeline outputs, monitoring captures)"
  value       = module.storage.artifacts_bucket_name
}

output "sagemaker_execution_role_arn" {
  description = "SageMaker execution role ARN"
  value       = module.iam.sagemaker_execution_role_arn
}

output "glue_job_role_arn" {
  description = "Glue job role ARN"
  value       = module.iam.glue_job_role_arn
}

output "glue_zone_hourly_job_name" {
  description = "Glue job that builds processed/zone_hourly/"
  value       = module.glue.zone_hourly_job_name
}

output "model_package_group_name" {
  description = "SageMaker model package group the pipeline registers into"
  value       = module.registry.model_package_group_name
}

output "pipeline_name" {
  description = "Name scripts/run_pipeline.py gives the SageMaker pipeline"
  value       = local.zone_demand_name
}

output "mlflow_app_arn" {
  description = "MLflow App ARN (tracking URI) for the pipeline; empty when create_mlflow_app = false"
  value       = try(module.mlflow[0].app_arn, "")
}

output "github_actions_role_arn" {
  description = "Role terraform-plan.yml assumes via OIDC"
  value       = module.iam.github_actions_role_arn
}

output "github_pipeline_role_arn" {
  description = "Role run-pipeline.yml assumes via OIDC"
  value       = module.iam.github_pipeline_role_arn
}

output "github_apply_role_arn" {
  description = "Role terraform-apply.yml assumes via OIDC"
  value       = module.iam.github_apply_role_arn
}

output "endpoint_name" {
  description = "SageMaker endpoint the deployment Lambda creates on approval"
  value       = local.endpoint_name
}

output "deploy_function_name" {
  description = "Deployment Lambda (logs: /aws/lambda/<name>)"
  value       = module.deploy.function_name
}

output "alerts_topic_arn" {
  description = "SNS alerts topic"
  value       = module.deploy.alerts_topic_arn
}

output "drift_function_name" {
  description = "Drift-check Lambda (hourly; scripts/run_drift_check.py runs it on demand)"
  value       = module.monitoring.function_name
}

output "drift_baseline_function_name" {
  description = "Lambda that builds the deployed version's drift baseline when the endpoint reaches InService"
  value       = module.monitoring.baseline_function_name
}

output "drift_baseline_alarm_name" {
  description = "CloudWatch alarm on drift-baseline Lambda errors (email via the alerts topic)"
  value       = module.monitoring.baseline_alarm_name
}

output "quality_function_name" {
  description = "Model-quality Lambda (hourly; scripts/run_quality_check.py runs it on demand)"
  value       = module.monitoring.quality_function_name
}

output "quality_alarm_name" {
  description = "CloudWatch alarm on MAEvsEvaluation (email via the alerts topic)"
  value       = module.monitoring.quality_alarm_name
}

output "ct_state_machine_arn" {
  description = "Continuous-training flow (one execution per released month, named month-YYYY-MM)"
  value       = module.ct.state_machine_arn
}

output "ct_router_function_name" {
  description = "Continuous-training router Lambda (logs every decision about an uploaded month)"
  value       = module.ct.router_function_name
}

output "drift_alarm_name" {
  description = "CloudWatch alarm on MaxFeatureDrift (email via the alerts topic)"
  value       = module.monitoring.alarm_name
}

output "github_oidc_subjects" {
  description = "Exact OIDC subjects the CI roles trust; compare with the sub in CloudTrail if an assume-role fails"
  value       = module.iam.github_oidc_subjects
}
