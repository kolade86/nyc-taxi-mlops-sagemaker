# Offline test of the drift monitor wiring: mocked AWS provider, plan only,
# no credentials. Run with: terraform -chdir=terraform/modules/monitoring test

mock_provider "aws" {}

variables {
  function_name         = "nyc-taxi-mlops-dev-drift-check"
  lambda_role_arn       = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-drift-lambda"
  scheduler_role_arn    = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-drift-scheduler"
  source_dir            = "../../../src/monitoring"
  endpoint_name         = "nyc-taxi-mlops-dev-zone-demand"
  artifacts_bucket_name = "nyc-taxi-mlops-dev-000000000000-artifacts"
  metric_namespace      = "nyc-taxi-mlops/drift"
  alerts_topic_arn      = "arn:aws:sns:us-east-1:000000000000:nyc-taxi-mlops-dev-alerts"

  baseline_function_name   = "nyc-taxi-mlops-dev-drift-baseline"
  baseline_lambda_role_arn = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-drift-baseline-lambda"
  model_package_group_name = "nyc-taxi-mlops-dev-zone-demand"

  quality_function_name      = "nyc-taxi-mlops-dev-quality-check"
  quality_lambda_role_arn    = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-quality-lambda"
  quality_scheduler_role_arn = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-quality-scheduler"
  quality_metric_namespace   = "nyc-taxi-mlops/quality"
  evaluate_source_path       = "../../../src/pipeline/evaluate.py"
  pandas_layer_arn           = "arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python312:32"
}

run "alarm_on_max_feature_drift_to_the_alerts_topic" {
  command = plan

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.namespace == "nyc-taxi-mlops/drift"
    error_message = "the alarm must watch our custom namespace"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.metric_name == "MaxFeatureDrift" && aws_cloudwatch_metric_alarm.drift.statistic == "Maximum" && aws_cloudwatch_metric_alarm.drift.period == 300
    error_message = "the alarm must watch MaxFeatureDrift (Maximum, 5-minute periods so a check alarms within minutes)"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.dimensions == tomap({ EndpointName = "nyc-taxi-mlops-dev-zone-demand" })
    error_message = "the alarm must be for this endpoint (dimension EndpointName only, as the Lambda publishes it)"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.threshold == 0.1 && aws_cloudwatch_metric_alarm.drift.comparison_operator == "GreaterThanOrEqualToThreshold"
    error_message = "drift means a distance >= 0.1"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.alarm_actions == toset([var.alerts_topic_arn])
    error_message = "the alarm must notify the alerts topic"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.drift.treat_missing_data == "notBreaching"
    error_message = "skipped checks (no drift value) must not alarm"
  }
}

run "lambda_and_hourly_schedule" {
  command = plan

  assert {
    condition     = aws_lambda_function.drift.environment[0].variables["METRIC_NAMESPACE"] == aws_cloudwatch_metric_alarm.drift.namespace
    error_message = "the Lambda must publish to the namespace the alarm watches"
  }

  assert {
    condition     = aws_lambda_function.drift.environment[0].variables["ENDPOINT_NAME"] == aws_cloudwatch_metric_alarm.drift.dimensions["EndpointName"]
    error_message = "the Lambda's EndpointName dimension must match the alarm's"
  }

  assert {
    condition     = aws_lambda_function.drift.environment[0].variables["MIN_ROWS"] == "500" && aws_lambda_function.drift.environment[0].variables["DRIFT_THRESHOLD"] == "0.1"
    error_message = "Lambda settings must match the documented minimum rows and threshold"
  }

  assert {
    condition     = aws_lambda_function.drift.runtime == "python3.12" && aws_lambda_function.drift.handler == "drift_lambda.handler"
    error_message = "Python 3.12, handler drift_lambda.handler"
  }

  assert {
    condition     = aws_scheduler_schedule.drift.schedule_expression == "cron(5 * * * ? *)"
    error_message = "the check runs hourly, 5 minutes past the hour"
  }

  assert {
    condition     = aws_scheduler_schedule.drift.target[0].role_arn == var.scheduler_role_arn
    error_message = "the schedule must invoke the Lambda with the scheduler role"
  }
}

run "baseline_built_when_the_endpoint_reaches_in_service" {
  command = plan

  assert {
    condition = jsondecode(aws_cloudwatch_event_rule.endpoint_in_service.event_pattern) == {
      source      = ["aws.sagemaker"]
      detail-type = ["SageMaker Endpoint State Change"]
      detail = {
        EndpointName   = ["nyc-taxi-mlops-dev-zone-demand"]
        EndpointStatus = ["IN_SERVICE", "InService"]
      }
    }
    error_message = "the rule must match this endpoint reaching InService, and nothing else"
  }

  assert {
    condition     = aws_lambda_function.baseline.handler == "baseline_lambda.handler" && aws_lambda_function.baseline.role == var.baseline_lambda_role_arn
    error_message = "the rule's Lambda runs baseline_lambda.handler as the baseline role"
  }

  assert {
    condition     = aws_lambda_function.baseline.environment[0].variables["ENDPOINT_NAME"] == aws_lambda_function.drift.environment[0].variables["ENDPOINT_NAME"] && aws_lambda_function.baseline.environment[0].variables["BASELINE_PREFIX"] == aws_lambda_function.drift.environment[0].variables["BASELINE_PREFIX"] && aws_lambda_function.baseline.environment[0].variables["ARTIFACTS_BUCKET"] == aws_lambda_function.drift.environment[0].variables["ARTIFACTS_BUCKET"]
    error_message = "the baseline must be written where the drift check looks for it"
  }

  assert {
    condition     = aws_lambda_function.baseline.environment[0].variables["MODEL_PACKAGE_GROUP"] == "nyc-taxi-mlops-dev-zone-demand"
    error_message = "the Lambda must check the served model comes from our model package group"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.baseline_errors.metric_name == "Errors" && aws_cloudwatch_metric_alarm.baseline_errors.dimensions == tomap({ FunctionName = "nyc-taxi-mlops-dev-drift-baseline" })
    error_message = "the alarm must watch the baseline Lambda's errors"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.baseline_errors.alarm_actions == toset([var.alerts_topic_arn]) && aws_cloudwatch_metric_alarm.baseline_errors.threshold == 1
    error_message = "a failed build must email the alerts topic"
  }
}

run "model_quality_alarm_and_hourly_check" {
  command = plan

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality.namespace == "nyc-taxi-mlops/quality" && aws_lambda_function.quality.environment[0].variables["METRIC_NAMESPACE"] == aws_cloudwatch_metric_alarm.quality.namespace
    error_message = "the quality Lambda must publish to the namespace its alarm watches"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality.metric_name == "MAEvsEvaluation" && aws_cloudwatch_metric_alarm.quality.statistic == "Maximum" && aws_cloudwatch_metric_alarm.quality.period == 300
    error_message = "the alarm must watch MAEvsEvaluation (Maximum, 5-minute periods)"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality.dimensions == tomap({ EndpointName = "nyc-taxi-mlops-dev-zone-demand" })
    error_message = "the alarm must watch the per-endpoint series (no ModelVersion), so it survives new versions"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality.threshold == 1.25 && aws_cloudwatch_metric_alarm.quality.comparison_operator == "GreaterThanThreshold" && aws_lambda_function.quality.environment[0].variables["MAE_RATIO_THRESHOLD"] == "1.25"
    error_message = "degraded means MAE more than 1.25x the evaluation MAE, in the alarm and in the Lambda"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality.alarm_actions == toset([var.alerts_topic_arn]) && aws_cloudwatch_metric_alarm.quality.treat_missing_data == "notBreaching"
    error_message = "the alarm must notify the alerts topic, and skipped checks must not alarm"
  }

  assert {
    condition     = aws_lambda_function.quality.environment[0].variables["MIN_MATCHED_ROWS"] == "2000" && aws_lambda_function.quality.environment[0].variables["GROUND_TRUTH_DELAY_HOURS"] == "0"
    error_message = "the Lambda must use the measured minimum rows and the documented delay"
  }

  assert {
    condition     = aws_lambda_function.quality.layers == tolist([var.pandas_layer_arn]) && aws_lambda_function.quality.handler == "quality_lambda.handler"
    error_message = "the quality Lambda needs the pandas layer (numpy for evaluate.py)"
  }

  assert {
    condition     = aws_scheduler_schedule.quality.schedule_expression == "cron(10 * * * ? *)" && aws_scheduler_schedule.quality.target[0].role_arn == var.quality_scheduler_role_arn
    error_message = "the check runs hourly at 10 past, invoked with the quality scheduler role"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.quality_errors.dimensions == tomap({ FunctionName = "nyc-taxi-mlops-dev-quality-check" }) && aws_cloudwatch_metric_alarm.quality_errors.alarm_actions == toset([var.alerts_topic_arn])
    error_message = "a failing quality check must email the alerts topic"
  }
}
