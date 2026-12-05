output "router_function_name" {
  description = "Name of the continuous-training router Lambda"
  value       = aws_lambda_function.router.function_name
}

output "state_machine_arn" {
  description = "ARN of the continuous-training Step Functions flow"
  value       = aws_sfn_state_machine.flow.arn
}

output "flow_alarm_name" {
  description = "CloudWatch alarm on failed continuous-training flows"
  value       = aws_cloudwatch_metric_alarm.flow_failed.alarm_name
}
