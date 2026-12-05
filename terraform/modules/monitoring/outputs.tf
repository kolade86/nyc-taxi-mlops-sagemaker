output "function_name" {
  description = "Name of the drift-check Lambda"
  value       = aws_lambda_function.drift.function_name
}

output "schedule_name" {
  description = "EventBridge Scheduler schedule that runs the check hourly"
  value       = aws_scheduler_schedule.drift.name
}

output "baseline_function_name" {
  description = "Name of the drift-baseline Lambda"
  value       = aws_lambda_function.baseline.function_name
}

output "baseline_rule_name" {
  description = "EventBridge rule that runs the baseline Lambda when the endpoint reaches InService"
  value       = aws_cloudwatch_event_rule.endpoint_in_service.name
}

output "baseline_alarm_name" {
  description = "CloudWatch alarm on drift-baseline Lambda errors"
  value       = aws_cloudwatch_metric_alarm.baseline_errors.alarm_name
}

output "alarm_name" {
  description = "CloudWatch alarm on MaxFeatureDrift"
  value       = aws_cloudwatch_metric_alarm.drift.alarm_name
}
