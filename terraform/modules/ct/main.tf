# Continuous training: a new month of trip data lands -> Glue -> pipeline.
#
#   s3://<data>/raw/yellow/year=YYYY/month=MM/<file>   (Object Created)
#     -> EventBridge rule (this bucket, raw/yellow/ only)
#     -> router Lambda src/ct/ct_router.py
#          checks the month against the manifest, applies the month rule
#          (src/ct/months.py), starts one flow per month ("month-YYYY-MM")
#     -> Step Functions flow (flow.asl.json.tftpl)
#          Glue zone_hourly for the month and its train months
#          -> waits while another execution of the pipeline is running
#          -> StartPipelineExecution (TrainMonth/TestMonth from the rule)
#          -> waits and records the outcome: registered, rejected by a gate,
#             or failed
#
# Why Step Functions for the flow: the Glue job runs for minutes and the
# pipeline for about 10, longer than a Lambda should wait; the .sync Glue
# integration and the wait loop need no code, retries are declarative, and
# each run is a picture of what happened (the execution graph and history
# are the evidence). The router is a small Lambda because validating against
# the manifest and naming the execution after the month (the idempotency key)
# is clearer and testable in Python.
#
# It never approves or deploys: a registered candidate is
# PendingManualApproval, and approval stays with a person.

locals {
  router_zip = "${path.root}/.terraform/build/ct_router.zip"
}

# ---- Router Lambda --------------------------------------------------------------

# The month list and rule as JSON, rendered by the caller from
# config/data.yaml and config/data-manifest.json
data "archive_file" "router" {
  type        = "zip"
  output_path = local.router_zip

  source {
    filename = "months.py"
    content  = file("${var.source_dir}/months.py")
  }
  source {
    filename = "ct_router.py"
    content  = file("${var.source_dir}/ct_router.py")
  }
  source {
    filename = "ct_config.json"
    content  = var.ct_config_json
  }
}

resource "aws_cloudwatch_log_group" "router" {
  name              = "/aws/lambda/${var.router_function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "router" {
  function_name    = var.router_function_name
  description      = "Continuous training: route a new month in raw/yellow/ to the flow (manifest months only, one flow per month)"
  role             = var.router_role_arn
  runtime          = "python3.12"
  handler          = "ct_router.handler"
  filename         = data.archive_file.router.output_path
  source_code_hash = data.archive_file.router.output_base64sha256
  timeout          = 30
  memory_size      = 128

  environment {
    variables = {
      DATA_BUCKET       = var.data_bucket_name
      STATE_MACHINE_ARN = aws_sfn_state_machine.flow.arn
    }
  }

  depends_on = [aws_cloudwatch_log_group.router]
}

# EventBridge invokes asynchronously; a failed invocation is retried twice
resource "aws_lambda_function_event_invoke_config" "router" {
  function_name                = aws_lambda_function.router.function_name
  maximum_retry_attempts       = 2
  maximum_event_age_in_seconds = 3600
}

# ---- Flow -------------------------------------------------------------------------

resource "aws_sfn_state_machine" "flow" {
  name     = var.state_machine_name
  role_arn = var.flow_role_arn
  type     = "STANDARD"

  definition = templatefile("${path.module}/flow.asl.json.tftpl", {
    glue_job_name = var.glue_job_name
    pipeline_name = var.pipeline_name
    # One check a minute: 90 minutes for a pipeline that takes about 10
    max_polls = 90
    # Waiting for another execution to finish: every 2 minutes, up to 2 hours
    max_waits = 60
  })
}

# ---- Trigger: objects created under raw/yellow/ -----------------------------------

resource "aws_cloudwatch_event_rule" "new_month" {
  name        = "${var.router_function_name}-on-new-month"
  description = "A file was uploaded under raw/yellow/ in ${var.data_bucket_name}"

  event_pattern = jsonencode({
    source      = ["aws.s3"]
    detail-type = ["Object Created"]
    detail = {
      bucket = { name = [var.data_bucket_name] }
      object = { key = [{ prefix = "raw/yellow/" }] }
    }
  })
}

resource "aws_cloudwatch_event_target" "router" {
  rule = aws_cloudwatch_event_rule.new_month.name
  arn  = aws_lambda_function.router.arn

  retry_policy {
    maximum_retry_attempts       = 4
    maximum_event_age_in_seconds = 3600
  }
}

resource "aws_lambda_permission" "events" {
  statement_id  = "AllowNewMonthRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.router.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.new_month.arn
}

# ---- Alarms -------------------------------------------------------------------------

# A failed flow: Glue failed, the pipeline couldn't be started, or it failed
# outside the gates (a gate rejecting the challenger is a normal outcome and
# ends the flow successfully)
resource "aws_cloudwatch_metric_alarm" "flow_failed" {
  alarm_name          = "${var.state_machine_name}-failed"
  alarm_description   = "Continuous training failed for a released month (Glue, pipeline start or pipeline error). See the execution in Step Functions: ${var.state_machine_name}."
  namespace           = "AWS/States"
  metric_name         = "ExecutionsFailed"
  dimensions          = { StateMachineArn = aws_sfn_state_machine.flow.arn }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [var.alerts_topic_arn]
  ok_actions          = [var.alerts_topic_arn]
}

resource "aws_cloudwatch_metric_alarm" "router_errors" {
  alarm_name          = "${var.router_function_name}-errors"
  alarm_description   = "The continuous-training router failed (a month to process missing from raw/, or AWS access failed). See ${aws_cloudwatch_log_group.router.name}."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.router.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [var.alerts_topic_arn]
  ok_actions          = [var.alerts_topic_arn]
}
