# Glue ETL: raw TLC trips -> trips per pickup zone per hour.
#
# The job script lives in src/glue/ and is uploaded here, so a terraform
# apply always runs the script that is in Git.

locals {
  script_key = "scripts/glue/zone_hourly.py"
}

resource "aws_s3_object" "zone_hourly_script" {
  bucket = var.artifacts_bucket_name
  key    = local.script_key
  source = var.zone_hourly_script_path
  # Re-upload whenever the file changes
  source_hash  = filemd5(var.zone_hourly_script_path)
  content_type = "text/x-python"
}

resource "aws_glue_job" "zone_hourly" {
  name        = "${var.project_name}-${var.environment}-zone-hourly"
  description = "NYC yellow taxi trips per pickup zone per hour, zero-filled grid"
  role_arn    = var.glue_role_arn

  glue_version      = "5.0"
  worker_type       = "G.1X"
  number_of_workers = 2
  timeout           = 30 # minutes
  max_retries       = 0

  command {
    name            = "glueetl"
    script_location = "s3://${var.artifacts_bucket_name}/${aws_s3_object.zone_hourly_script.key}"
    python_version  = "3"
  }

  # Override any of these per run with --arguments on start-job-run
  default_arguments = {
    "--job-language"                     = "python"
    "--job-bookmark-option"              = "job-bookmark-disable"
    "--enable-continuous-cloudwatch-log" = "true"
    "--input_path"                       = "s3://${var.data_bucket_name}/raw/yellow/"
    "--output_path"                      = "s3://${var.data_bucket_name}/processed/zone_hourly/"
    "--months"                           = join(",", var.months)
  }

  execution_property {
    max_concurrent_runs = 1
  }
}
