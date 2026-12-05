locals {
  environment = "dev"

  # Account ID is looked up, never hardcoded: the sandbox account changes
  # every session.
  account_id = data.aws_caller_identity.current.account_id

  # Created by bootstrap-backend.sh, not by Terraform
  state_bucket_name = "${var.project_name}-${local.account_id}-terraform-state"

  # config/data.yaml is the single list of months for ingestion and Glue
  data_config = yamldecode(file("${path.root}/../../../config/data.yaml"))
  months      = [for m in local.data_config.months : format("%04d-%02d", m.year, m.month)]

  # Continuous training: the router gets the month rule and the manifest's
  # months (role, key, size), from the same two files ingest_data.py and
  # run_pipeline.py read
  manifest = jsondecode(file("${path.root}/../../../config/data-manifest.json"))
  ct_config_json = jsonencode({
    train_months = try(local.data_config.training.train_months, 1)
    months = {
      for name, f in local.manifest.files :
      join("-", regex("year=(\\d{4})/month=(\\d{2})/", f.s3_key)) => {
        role       = f.role
        s3_key     = f.s3_key
        size_bytes = f.size_bytes
      } if startswith(f.s3_key, "raw/yellow/")
    }
  })
  ct_router_function_name = "${var.project_name}-${local.environment}-ct-router"
  ct_state_machine_name   = "${var.project_name}-${local.environment}-ct-flow"
  glue_job_name           = "${var.project_name}-${local.environment}-zone-hourly"

  # Model package group and SageMaker pipeline share this name
  zone_demand_name = "${var.project_name}-${local.environment}-zone-demand"

  # MLflow: the project's app, plus an app you chose explicitly (only if
  # mlflow_fallback_app_arn is set; see variables.tf)
  mlflow_app_name = "${var.project_name}-${local.environment}-mlflow"
  mlflow_app_arns = compact(concat(module.mlflow[*].app_arn, [var.mlflow_fallback_app_arn]))

  # Deployment: the endpoint shares the pipeline's name; the Lambda names
  # models and configs after it
  endpoint_name        = local.zone_demand_name
  deploy_function_name = "${var.project_name}-${local.environment}-deploy-endpoint"

  # Drift monitor (replaces Model Monitor)
  drift_function_name    = "${var.project_name}-${local.environment}-drift-check"
  drift_metric_namespace = "${var.project_name}/drift"
  # Builds the deployed version's baseline when the endpoint reaches InService
  baseline_function_name = "${var.project_name}-${local.environment}-drift-baseline"

  # Model quality: predictions vs actual trips. Its own namespace (not
  # <project>/drift: these are accuracy metrics, not drift)
  quality_function_name    = "${var.project_name}-${local.environment}-quality-check"
  quality_metric_namespace = "${var.project_name}/quality"
  # AWS-managed layer (account 336392948345 is AWS's, the same in every
  # region); gives the quality Lambda numpy for evaluate.py
  pandas_layer_arn = "arn:aws:lambda:${var.aws_region}:336392948345:layer:AWSSDKPandas-Python312:${var.pandas_layer_version}"
}

data "aws_caller_identity" "current" {}

module "storage" {
  source = "../../modules/storage"

  project_name = var.project_name
  environment  = local.environment
  account_id   = local.account_id
}

module "iam" {
  source = "../../modules/iam"

  project_name         = var.project_name
  environment          = local.environment
  aws_region           = var.aws_region
  account_id           = local.account_id
  data_bucket_arn      = module.storage.data_bucket_arn
  artifacts_bucket_arn = module.storage.artifacts_bucket_arn
  state_bucket_name    = local.state_bucket_name
  github_repo          = var.github_repo
  github_owner_id      = var.github_owner_id
  github_repo_id       = var.github_repo_id

  model_package_group_name = local.zone_demand_name
  pipeline_name            = local.zone_demand_name

  mlflow_enabled  = var.create_mlflow_app || var.mlflow_fallback_app_arn != ""
  mlflow_app_arns = local.mlflow_app_arns

  endpoint_name        = local.endpoint_name
  deploy_function_name = local.deploy_function_name

  drift_function_name    = local.drift_function_name
  drift_metric_namespace = local.drift_metric_namespace
  baseline_function_name = local.baseline_function_name

  quality_function_name    = local.quality_function_name
  quality_metric_namespace = local.quality_metric_namespace
  pandas_layer_arn         = local.pandas_layer_arn

  ct_router_function_name = local.ct_router_function_name
  ct_state_machine_name   = local.ct_state_machine_name
  glue_job_name           = local.glue_job_name
}

module "glue" {
  source = "../../modules/glue"

  project_name            = var.project_name
  environment             = local.environment
  data_bucket_name        = module.storage.data_bucket_name
  artifacts_bucket_name   = module.storage.artifacts_bucket_name
  glue_role_arn           = module.iam.glue_job_role_arn
  zone_hourly_script_path = "${path.root}/../../../src/glue/zone_hourly.py"
  months                  = local.months
}

module "registry" {
  source = "../../modules/registry"

  model_package_group_name = local.zone_demand_name
}

module "mlflow" {
  source = "../../modules/mlflow"
  count  = var.create_mlflow_app ? 1 : 0

  name               = local.mlflow_app_name
  artifact_store_uri = "s3://${module.storage.artifacts_bucket_name}/mlflow/"
  role_arn           = module.iam.mlflow_app_role_arn
}

module "deploy" {
  source = "../../modules/deploy"

  project_name                 = var.project_name
  environment                  = local.environment
  function_name                = local.deploy_function_name
  lambda_role_arn              = module.iam.deploy_lambda_role_arn
  lambda_source_path           = "${path.root}/../../../src/deploy/deploy_endpoint.py"
  endpoint_name                = local.endpoint_name
  model_package_group_name     = module.registry.model_package_group_name
  sagemaker_execution_role_arn = module.iam.sagemaker_execution_role_arn
  data_capture_s3_uri          = "s3://${module.storage.artifacts_bucket_name}/datacapture/"
  alert_email                  = var.alert_email
}

module "monitoring" {
  source = "../../modules/monitoring"

  function_name         = local.drift_function_name
  lambda_role_arn       = module.iam.drift_lambda_role_arn
  scheduler_role_arn    = module.iam.drift_scheduler_role_arn
  source_dir            = "${path.root}/../../../src/monitoring"
  endpoint_name         = local.endpoint_name
  artifacts_bucket_name = module.storage.artifacts_bucket_name
  metric_namespace      = local.drift_metric_namespace
  alerts_topic_arn      = module.deploy.alerts_topic_arn

  baseline_function_name   = local.baseline_function_name
  baseline_lambda_role_arn = module.iam.baseline_lambda_role_arn
  model_package_group_name = module.registry.model_package_group_name

  quality_function_name      = local.quality_function_name
  quality_lambda_role_arn    = module.iam.quality_lambda_role_arn
  quality_scheduler_role_arn = module.iam.quality_scheduler_role_arn
  quality_metric_namespace   = local.quality_metric_namespace
  evaluate_source_path       = "${path.root}/../../../src/pipeline/evaluate.py"
  pandas_layer_arn           = local.pandas_layer_arn
}

module "ct" {
  source = "../../modules/ct"

  router_function_name = local.ct_router_function_name
  router_role_arn      = module.iam.ct_router_role_arn
  state_machine_name   = local.ct_state_machine_name
  flow_role_arn        = module.iam.ct_flow_role_arn
  source_dir           = "${path.root}/../../../src/ct"
  ct_config_json       = local.ct_config_json
  data_bucket_name     = module.storage.data_bucket_name
  glue_job_name        = module.glue.zone_hourly_job_name
  pipeline_name        = local.zone_demand_name
  alerts_topic_arn     = module.deploy.alerts_topic_arn
}
