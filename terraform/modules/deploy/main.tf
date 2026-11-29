# Approval-triggered deployment.
#
#   Model Registry: a version's status changes to Approved (a human decision)
#     -> EventBridge rule (this group, Approved only)
#     -> Lambda src/deploy/deploy_endpoint.py
#     -> SageMaker model + endpoint config (data capture on) + endpoint
#
# The endpoint, its configs and models are created by the Lambda, not by
# Terraform (each approval makes new ones), so Terraform does not track them:
# scripts/delete_endpoint.py removes them.

locals {
  zip_path = "${path.root}/.terraform/build/deploy_endpoint.zip"
}

# ---- Lambda -------------------------------------------------------------------

data "archive_file" "lambda" {
  type        = "zip"
  source_file = var.lambda_source_path
  output_path = local.zip_path
}

# Created here (not by Lambda on first run) so it has a retention period and
# the function's role needs no logs:CreateLogGroup.
resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "deploy" {
  function_name    = var.function_name
  description      = "Deploys approved ${var.model_package_group_name} versions to ${var.endpoint_name}"
  role             = var.lambda_role_arn
  runtime          = "python3.12"
  handler          = "deploy_endpoint.handler"
  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256
  timeout          = 60
  memory_size      = 128

  environment {
    variables = {
      ENDPOINT_NAME       = var.endpoint_name
      MODEL_PACKAGE_GROUP = var.model_package_group_name
      EXECUTION_ROLE_ARN  = var.sagemaker_execution_role_arn
      DATA_CAPTURE_S3_URI = var.data_capture_s3_uri
      INSTANCE_TYPE       = var.instance_type
      INSTANCE_COUNT      = "1"
    }
  }

  depends_on = [aws_cloudwatch_log_group.lambda]
}

# EventBridge invokes Lambda asynchronously; a failed invocation (e.g. the
# endpoint is still updating) is retried twice by Lambda.
resource "aws_lambda_function_event_invoke_config" "deploy" {
  function_name                = aws_lambda_function.deploy.function_name
  maximum_retry_attempts       = 2
  maximum_event_age_in_seconds = 3600
}

# ---- EventBridge rule -------------------------------------------------------------

resource "aws_cloudwatch_event_rule" "approved" {
  name        = "${var.function_name}-on-approval"
  description = "A version in ${var.model_package_group_name} was approved"

  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Model Package State Change"]
    detail = {
      ModelPackageGroupName = [var.model_package_group_name]
      ModelApprovalStatus   = ["Approved"]
    }
  })
}

resource "aws_cloudwatch_event_target" "deploy" {
  rule = aws_cloudwatch_event_rule.approved.name
  arn  = aws_lambda_function.deploy.arn

  retry_policy {
    maximum_retry_attempts       = 4
    maximum_event_age_in_seconds = 3600
  }
}

# Lets this rule, and only this rule, invoke the function
resource "aws_lambda_permission" "events" {
  statement_id  = "AllowApprovalRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.deploy.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.approved.arn
}

# ---- Alerts (stage 6 reuses the topic) ---------------------------------------------

resource "aws_sns_topic" "alerts" {
  name = "${var.project_name}-${var.environment}-alerts"
}

# AWS emails a confirmation link first; alerts arrive only after it is clicked.
resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

resource "aws_cloudwatch_metric_alarm" "lambda_errors" {
  alarm_name          = "${var.function_name}-errors"
  alarm_description   = "The deployment Lambda failed: an approved model may not have been deployed. See ${aws_cloudwatch_log_group.lambda.name}."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.deploy.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  ok_actions          = [aws_sns_topic.alerts.arn]
}
