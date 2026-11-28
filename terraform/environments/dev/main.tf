locals {
  environment = "dev"

  # Account ID is looked up, never hardcoded: the sandbox account changes
  # every session.
  account_id = data.aws_caller_identity.current.account_id

  # Created by bootstrap-backend.sh, not by Terraform
  state_bucket_name = "${var.project_name}-${local.account_id}-terraform-state"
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
}
