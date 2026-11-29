# SageMaker Model Registry: the model package group the pipeline registers
# into. Each pipeline run that passes the quality gate adds a new version
# here with status PendingManualApproval.
#
# The pipeline itself is not managed by Terraform: scripts/run_pipeline.py
# upserts it with the SageMaker SDK, because its definition is generated
# from Python (src/pipeline/pipeline.py).

resource "aws_sagemaker_model_package_group" "this" {
  model_package_group_name        = var.model_package_group_name
  model_package_group_description = "NYC yellow taxi trips per pickup zone per hour, 24 h ahead"
}
