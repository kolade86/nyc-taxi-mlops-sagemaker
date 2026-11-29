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
