# SageMaker serverless MLflow App: experiment tracking for the pipeline.
#
# An MLflow App (not a tracking server: the sandbox blocks
# CreateMlflowTrackingServer) is serverless, so there is nothing to start or
# stop. It is created per session like everything else and costs nothing
# while idle.
#
# Runs and their metadata live in the app; artifacts (evaluation.json) go to
# s3://<artifacts bucket>/mlflow/. The pipeline's Model Registry is separate
# and stays the source of truth for what may be deployed, so the app's own
# automatic model registration is turned off.

resource "aws_sagemaker_mlflow_app" "this" {
  name                    = var.name
  artifact_store_uri      = var.artifact_store_uri
  role_arn                = var.role_arn
  model_registration_mode = "AutoModelRegistrationDisabled"

  timeouts {
    create = "30m"
    delete = "30m"
  }
}
