output "function_name" {
  description = "Name of the deployment Lambda"
  value       = aws_lambda_function.deploy.function_name
}

output "event_rule_name" {
  description = "EventBridge rule that triggers deployment on approval"
  value       = aws_cloudwatch_event_rule.approved.name
}

output "alerts_topic_arn" {
  description = "SNS topic for alerts (deployment failures; Model Monitor in stage 6)"
  value       = aws_sns_topic.alerts.arn
}

output "log_group_name" {
  description = "CloudWatch log group of the deployment Lambda"
  value       = aws_cloudwatch_log_group.lambda.name
}
