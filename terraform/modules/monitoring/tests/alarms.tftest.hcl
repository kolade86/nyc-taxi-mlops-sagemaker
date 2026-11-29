# Offline test of the drift alarm wiring: a mocked AWS provider, plan only,
# no credentials. Run with: terraform -chdir=terraform/modules/monitoring test

mock_provider "aws" {}

variables {
  endpoint_name    = "nyc-taxi-mlops-dev-zone-demand"
  alerts_topic_arn = "arn:aws:sns:us-east-1:000000000000:nyc-taxi-mlops-dev-alerts"
  schedule_names = {
    hourly   = "nyc-taxi-mlops-dev-zone-demand-data-quality"
    one_time = "nyc-taxi-mlops-dev-zone-demand-data-quality-now"
  }
}

run "one_alarm_per_schedule_to_the_alerts_topic" {
  command = plan

  assert {
    condition     = length(aws_cloudwatch_metric_alarm.drift) == 2
    error_message = "expected one drift alarm per schedule"
  }

  assert {
    condition     = alltrue([for a in aws_cloudwatch_metric_alarm.drift : a.alarm_actions == toset([var.alerts_topic_arn])])
    error_message = "every drift alarm must notify the alerts topic"
  }

  assert {
    condition     = alltrue([for a in aws_cloudwatch_metric_alarm.drift : a.threshold == 0.1 && a.comparison_operator == "GreaterThanOrEqualToThreshold"])
    error_message = "alarm threshold must match Model Monitor's default drift threshold (>= 0.1)"
  }

  assert {
    condition     = alltrue([for a in aws_cloudwatch_metric_alarm.drift : a.treat_missing_data == "notBreaching"])
    error_message = "hours without a run must not alarm"
  }
}

run "watches_every_feature_of_the_right_endpoint_and_schedule" {
  command = plan

  assert {
    condition = alltrue([
      for k, a in aws_cloudwatch_metric_alarm.drift : (
        toset(flatten([for q in a.metric_query : [for m in q.metric : m.metric_name]])) ==
        toset([for i in range(7) : "feature_baseline_drift__c${i}"])
      )
    ])
    error_message = "each alarm must watch feature_baseline_drift__c0 .. _c6"
  }

  assert {
    condition = alltrue(flatten([
      for k, a in aws_cloudwatch_metric_alarm.drift : [
        for q in a.metric_query : [
          for m in q.metric : (
            m.namespace == "/aws/sagemaker/Endpoints/data-metric" &&
            m.dimensions["EndpointName"] == var.endpoint_name &&
            m.dimensions["ScheduleName"] == var.schedule_names[k]
          )
        ]
      ]
    ]))
    error_message = "metrics must use the documented namespace and this endpoint's schedule dimensions"
  }

  assert {
    condition = alltrue([
      for a in aws_cloudwatch_metric_alarm.drift :
      length([for q in a.metric_query : q if q.return_data == true && q.expression == "MAX([c0, c1, c2, c3, c4, c5, c6])"]) == 1
    ])
    error_message = "the alarm must evaluate the maximum drift across all features"
  }
}
