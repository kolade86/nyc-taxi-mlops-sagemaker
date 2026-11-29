output "drift_alarm_names" {
  description = "CloudWatch alarms on Model Monitor drift, by schedule role"
  value       = { for k, a in aws_cloudwatch_metric_alarm.drift : k => a.alarm_name }
}
