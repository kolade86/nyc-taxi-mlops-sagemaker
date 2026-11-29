output "function_name" {
  description = "Name of the drift-check Lambda"
  value       = aws_lambda_function.drift.function_name
}

output "schedule_name" {
  description = "EventBridge Scheduler schedule that runs the check hourly"
  value       = aws_scheduler_schedule.drift.name
}

output "alarm_name" {
  description = "CloudWatch alarm on MaxFeatureDrift"
  value       = aws_cloudwatch_metric_alarm.drift.alarm_name
}
