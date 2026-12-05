# Drift monitor: our replacement for SageMaker Model Monitor.
#
# Model Monitor is closed to new customers; in the sandbox
# CreateDataQualityJobDefinition fails with "This operation is in maintenance
# mode and is not available to new customers." So, following AWS's suggested
# replacement (managed services + your own drift logic):
#
#   EventBridge Scheduler (hourly) -> Lambda src/monitoring/drift_lambda.py
#     reads the last hour of captured requests (s3://<artifacts>/datacapture/)
#     compares each feature with the deployed version's baseline
#       (s3://<artifacts>/monitoring/baseline/v<N>/)
#     -> CloudWatch metrics (FeatureDrift, MaxFeatureDrift, RowsAnalysed)
#     -> JSON report in s3://<artifacts>/monitoring/reports/
#   CloudWatch alarm: MaxFeatureDrift >= 0.1 -> alerts topic (email)
#
#   Endpoint state change to InService -> EventBridge rule
#     -> Lambda src/monitoring/baseline_lambda.py: builds the served version's
#        baseline if it has none (scripts/setup_drift_baseline.py is the
#        manual fallback); errors alarm to the alerts topic
#
# Everything here is Terraform-owned: unlike Model Monitor schedules, nothing
# needs the endpoint to exist at apply time. The Lambda skips cleanly until
# the endpoint and a baseline are there.

# ---- Lambda ---------------------------------------------------------------------

# Pure Python (standard library + boto3 from the runtime): just these files,
# no layer. drift.py is shared with scripts/drift_analysis.py; baseline.py
# gives the baseline's key; capture.py reads capture files (shared with the
# quality check).
data "archive_file" "drift" {
  type        = "zip"
  output_path = "${path.root}/.terraform/build/drift_lambda.zip"

  source {
    filename = "drift.py"
    content  = file("${var.source_dir}/drift.py")
  }
  source {
    filename = "baseline.py"
    content  = file("${var.source_dir}/baseline.py")
  }
  source {
    filename = "capture.py"
    content  = file("${var.source_dir}/capture.py")
  }
  source {
    filename = "drift_lambda.py"
    content  = file("${var.source_dir}/drift_lambda.py")
  }
}

resource "aws_cloudwatch_log_group" "drift" {
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "drift" {
  function_name    = var.function_name
  description      = "Hourly feature drift check on ${var.endpoint_name} captured requests"
  role             = var.lambda_role_arn
  runtime          = "python3.12"
  handler          = "drift_lambda.handler"
  filename         = data.archive_file.drift.output_path
  source_code_hash = data.archive_file.drift.output_base64sha256
  # A window of a few thousand requests and a 0.5 MB baseline: seconds of work
  timeout     = 120
  memory_size = 512

  environment {
    variables = {
      ENDPOINT_NAME    = var.endpoint_name
      ARTIFACTS_BUCKET = var.artifacts_bucket_name
      CAPTURE_PREFIX   = "datacapture/"
      BASELINE_PREFIX  = "monitoring/baseline/"
      REPORTS_PREFIX   = "monitoring/reports/"
      METRIC_NAMESPACE = var.metric_namespace
      MIN_ROWS         = tostring(var.min_rows)
      DRIFT_THRESHOLD  = tostring(var.drift_threshold)
    }
  }

  depends_on = [aws_cloudwatch_log_group.drift]
}

# ---- Hourly schedule ---------------------------------------------------------------

resource "aws_scheduler_schedule" "drift" {
  name        = "${var.function_name}-hourly"
  description = "Run the drift check on the previous hour of captured requests"

  # 5 minutes past each hour: capture files land a few minutes after requests
  schedule_expression          = var.schedule_expression
  schedule_expression_timezone = "UTC"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_lambda_function.drift.arn
    role_arn = var.scheduler_role_arn
    input    = jsonencode({}) # default window: the last hour

    retry_policy {
      maximum_retry_attempts       = 2
      maximum_event_age_in_seconds = 1800
    }
  }
}

# ---- Alarm ---------------------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "drift" {
  alarm_name        = "${var.endpoint_name}-feature-drift"
  alarm_description = "Feature drift >= ${var.drift_threshold} on ${var.endpoint_name}: live requests no longer look like the training data. Details: python scripts/run_drift_check.py --list 1"

  namespace   = var.metric_namespace
  metric_name = "MaxFeatureDrift"
  dimensions  = { EndpointName = var.endpoint_name }
  statistic   = "Maximum"
  # 5-minute periods: each check publishes one datapoint (stamped with the
  # check time), which the alarm evaluates within minutes instead of waiting
  # for an hour-long period to complete. Periods without a check are missing
  # data, treated as not breaching.
  period = 300

  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = var.drift_threshold
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  # Skipped checks (too few requests) publish no drift value: not a problem
  treat_missing_data = "notBreaching"
  alarm_actions      = [var.alerts_topic_arn]
}

# ---- Baseline: built when the endpoint reaches InService -----------------------------
#
# Why this trigger, not the deployment Lambda finishing the job: the deploy
# Lambda only starts CreateEndpoint/UpdateEndpoint (about 4 minutes to
# InService) and returns; at that point the new version isn't serving yet
# and the update may still fail and roll back. SageMaker emits InService
# after every create and every update, including updates not made by the
# deploy Lambda and rollbacks, and the baseline Lambda re-reads what the
# endpoint serves at that moment, so the baseline always matches the
# version in service.

# Same code as scripts/setup_drift_baseline.py (baseline.py), plus drift.py
data "archive_file" "baseline" {
  type        = "zip"
  output_path = "${path.root}/.terraform/build/drift_baseline_lambda.zip"

  source {
    filename = "drift.py"
    content  = file("${var.source_dir}/drift.py")
  }
  source {
    filename = "baseline.py"
    content  = file("${var.source_dir}/baseline.py")
  }
  source {
    filename = "baseline_lambda.py"
    content  = file("${var.source_dir}/baseline_lambda.py")
  }
}

resource "aws_cloudwatch_log_group" "baseline" {
  name              = "/aws/lambda/${var.baseline_function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "baseline" {
  function_name    = var.baseline_function_name
  description      = "Builds the drift baseline for the version ${var.endpoint_name} serves, on InService"
  role             = var.baseline_lambda_role_arn
  runtime          = "python3.12"
  handler          = "baseline_lambda.handler"
  filename         = data.archive_file.baseline.output_path
  source_code_hash = data.archive_file.baseline.output_base64sha256
  # 143,780 feature rows (5.7 MB of CSV) for the real August run: 0.4 s on a
  # laptop, a few seconds here; generous margins
  timeout     = 120
  memory_size = 512

  environment {
    variables = {
      ENDPOINT_NAME       = var.endpoint_name
      MODEL_PACKAGE_GROUP = var.model_package_group_name
      ARTIFACTS_BUCKET    = var.artifacts_bucket_name
      BASELINE_PREFIX     = "monitoring/baseline/"
    }
  }

  depends_on = [aws_cloudwatch_log_group.baseline]
}

# EventBridge invokes asynchronously; a failed build is retried twice before
# it counts as failed for good (each failed attempt also counts in Errors)
resource "aws_lambda_function_event_invoke_config" "baseline" {
  function_name                = aws_lambda_function.baseline.function_name
  maximum_retry_attempts       = 2
  maximum_event_age_in_seconds = 3600
}

resource "aws_cloudwatch_event_rule" "endpoint_in_service" {
  name        = "${var.baseline_function_name}-on-in-service"
  description = "${var.endpoint_name} reached InService (created or updated): build its version's drift baseline"

  # AWS's sample event spells the status IN_SERVICE (the API says
  # InService); both are matched, and the Lambda re-reads the endpoint anyway
  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Endpoint State Change"]
    detail = {
      EndpointName   = [var.endpoint_name]
      EndpointStatus = ["IN_SERVICE", "InService"]
    }
  })
}

resource "aws_cloudwatch_event_target" "baseline" {
  rule = aws_cloudwatch_event_rule.endpoint_in_service.name
  arn  = aws_lambda_function.baseline.arn

  retry_policy {
    maximum_retry_attempts       = 4
    maximum_event_age_in_seconds = 3600
  }
}

# Lets this rule, and only this rule, invoke the function
resource "aws_lambda_permission" "baseline_events" {
  statement_id  = "AllowInServiceRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.baseline.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.endpoint_in_service.arn
}

resource "aws_cloudwatch_metric_alarm" "baseline_errors" {
  alarm_name          = "${var.baseline_function_name}-errors"
  alarm_description   = "The drift baseline for the deployed version could not be built, so drift checks skip. See ${aws_cloudwatch_log_group.baseline.name}; fallback: python scripts/setup_drift_baseline.py"
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.baseline.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [var.alerts_topic_arn]
  ok_actions          = [var.alerts_topic_arn]
}

# ---- Model quality: predictions vs actual trips, hourly ---------------------------
#
# Drift says the inputs changed; this says whether the model is worse.
#   EventBridge Scheduler (hourly) -> Lambda src/monitoring/quality_lambda.py
#     captured requests + responses with their inference ID ("<zone>|<hour>")
#     joined with s3://<artifacts>/monitoring/ground_truth/<YYYY-MM>.json
#     MAE, RMSE, WAPE by src/pipeline/evaluate.py's own functions
#     -> CloudWatch <project>/quality: ModelMAE, ModelWAPE, MatchedRows,
#        MAEvsEvaluation (live MAE / the version's evaluation MAE)
#     -> JSON report in s3://<artifacts>/monitoring/quality/
#   CloudWatch alarm: MAEvsEvaluation > 1.25 -> alerts topic (email)

# evaluate.py (numpy) runs unchanged thanks to the AWS-managed AWS SDK for
# pandas layer, so live metrics are computed by the code that scored the
# model in the pipeline.
data "archive_file" "quality" {
  type        = "zip"
  output_path = "${path.root}/.terraform/build/quality_lambda.zip"

  dynamic "source" {
    for_each = toset(["drift.py", "baseline.py", "capture.py", "ground_truth.py", "quality.py", "quality_lambda.py"])
    content {
      filename = source.value
      content  = file("${var.source_dir}/${source.value}")
    }
  }
  source {
    filename = "evaluate.py"
    content  = file(var.evaluate_source_path)
  }
}

resource "aws_cloudwatch_log_group" "quality" {
  name              = "/aws/lambda/${var.quality_function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "quality" {
  function_name    = var.quality_function_name
  description      = "Hourly model-quality check on ${var.endpoint_name}: predictions vs actual trips"
  role             = var.quality_lambda_role_arn
  runtime          = "python3.12"
  handler          = "quality_lambda.handler"
  filename         = data.archive_file.quality.output_path
  source_code_hash = data.archive_file.quality.output_base64sha256
  layers           = [var.pandas_layer_arn]
  # A few thousand captured requests and two 0.45 MB ground-truth files;
  # most of the time is importing numpy/pandas on a cold start
  timeout     = 120
  memory_size = 1024

  environment {
    variables = {
      ENDPOINT_NAME            = var.endpoint_name
      MODEL_PACKAGE_GROUP      = var.model_package_group_name
      ARTIFACTS_BUCKET         = var.artifacts_bucket_name
      CAPTURE_PREFIX           = "datacapture/"
      GROUND_TRUTH_PREFIX      = "monitoring/ground_truth/"
      REPORTS_PREFIX           = "monitoring/quality/"
      METRIC_NAMESPACE         = var.quality_metric_namespace
      MIN_MATCHED_ROWS         = tostring(var.min_matched_rows)
      MAE_RATIO_THRESHOLD      = tostring(var.mae_ratio_threshold)
      GROUND_TRUTH_DELAY_HOURS = tostring(var.ground_truth_delay_hours)
    }
  }

  depends_on = [aws_cloudwatch_log_group.quality]
}

resource "aws_scheduler_schedule" "quality" {
  name        = "${var.quality_function_name}-hourly"
  description = "Run the model-quality check on the previous hour of captured requests"

  # 10 past: after the drift check, once the previous hour's captures landed
  schedule_expression          = var.quality_schedule_expression
  schedule_expression_timezone = "UTC"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_lambda_function.quality.arn
    role_arn = var.quality_scheduler_role_arn
    input    = jsonencode({}) # default window: the hour ending GROUND_TRUTH_DELAY_HOURS ago

    retry_policy {
      maximum_retry_attempts       = 2
      maximum_event_age_in_seconds = 1800
    }
  }
}

resource "aws_cloudwatch_metric_alarm" "quality" {
  alarm_name        = "${var.endpoint_name}-model-quality"
  alarm_description = "Live MAE more than ${var.mae_ratio_threshold}x the deployed version's evaluation MAE on ${var.endpoint_name}: the model is measurably worse on real outcomes. Details: python scripts/run_quality_check.py --list 1"

  namespace   = var.quality_metric_namespace
  metric_name = "MAEvsEvaluation"
  # EndpointName only: the Lambda publishes this series for every version
  # (and a per-version one), so the alarm needs no change on a new version
  dimensions = { EndpointName = var.endpoint_name }
  statistic  = "Maximum"
  # One datapoint per check, stamped with the check time (like the drift
  # alarm): evaluated within minutes
  period = 300

  comparison_operator = "GreaterThanThreshold"
  threshold           = var.mae_ratio_threshold
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  # Skipped checks (too few matched rows) publish no ratio: not a problem
  treat_missing_data = "notBreaching"
  alarm_actions      = [var.alerts_topic_arn]
}

resource "aws_cloudwatch_metric_alarm" "quality_errors" {
  alarm_name          = "${var.quality_function_name}-errors"
  alarm_description   = "The model-quality check failed (deployed version or its evaluation MAE not found, or AWS access failed). See ${aws_cloudwatch_log_group.quality.name}."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.quality.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [var.alerts_topic_arn]
  ok_actions          = [var.alerts_topic_arn]
}
