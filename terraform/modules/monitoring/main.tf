# Alarm on Model Monitor's data-quality drift metrics.
#
# The monitoring schedules themselves are NOT in Terraform: a schedule must
# name an existing endpoint, and the endpoint is created by the deployment
# Lambda when a version is approved (stage 5), so it doesn't exist at apply
# time. scripts/setup_monitoring.py creates the baseline and schedules once
# the endpoint is InService. This alarm only needs the endpoint and schedule
# *names*, which are fixed, so it can live here and be ready in advance.
#
# Why a CloudWatch alarm and not an EventBridge rule: data-quality runs with
# CloudWatch metrics enabled publish feature_baseline_drift_<feature> for
# every feature (documented: namespace /aws/sagemaker/Endpoints/data-metric,
# dimensions EndpointName and ScheduleName). SageMaker documents no
# EventBridge event for monitoring runs or "CompletedWithViolations"; the
# processing-job state change event it does document doesn't include the
# violation outcome. So the metric is the documented, reliable signal.
#
# Captured requests have no header, so features are named _c0.._c6 in the
# training feature order (src/pipeline/features.py FEATURES).

locals {
  metric_ids = { for i, column in var.feature_columns : "c${i}" => column }
}

resource "aws_cloudwatch_metric_alarm" "drift" {
  for_each = var.schedule_names

  alarm_name        = "${each.value}-drift"
  alarm_description = "Model Monitor (${each.key} schedule ${each.value}) measured feature drift >= ${var.drift_threshold} on ${var.endpoint_name}: live requests no longer look like the training data. Details: python scripts/monitoring_report.py"

  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = var.drift_threshold
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  # No run in a period = no drift measured, not a problem
  treat_missing_data = "notBreaching"
  alarm_actions      = [var.alerts_topic_arn]

  # The largest drift distance across all features
  metric_query {
    id          = "drift"
    expression  = "MAX([${join(", ", keys(local.metric_ids))}])"
    label       = "Max feature drift distance"
    return_data = true
  }

  dynamic "metric_query" {
    for_each = local.metric_ids
    content {
      id = metric_query.key
      metric {
        namespace   = var.metric_namespace
        metric_name = "feature_baseline_drift_${metric_query.value}"
        period      = var.period_seconds
        stat        = "Maximum"
        dimensions = {
          EndpointName = var.endpoint_name
          ScheduleName = each.value
        }
      }
    }
  }
}
