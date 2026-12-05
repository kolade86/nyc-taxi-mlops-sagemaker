# Offline test of the continuous-training wiring: mocked AWS provider, plan
# only, no credentials. Run with: terraform -chdir=terraform/modules/ct test

mock_provider "aws" {}

variables {
  router_function_name = "nyc-taxi-mlops-dev-ct-router"
  router_role_arn      = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-ct-router"
  state_machine_name   = "nyc-taxi-mlops-dev-ct-flow"
  flow_role_arn        = "arn:aws:iam::000000000000:role/nyc-taxi-mlops-dev-ct-flow"
  source_dir           = "../../../src/ct"
  ct_config_json       = "{\"train_months\": 1, \"months\": {}}"
  data_bucket_name     = "nyc-taxi-mlops-dev-000000000000-data"
  glue_job_name        = "nyc-taxi-mlops-dev-zone-hourly"
  pipeline_name        = "nyc-taxi-mlops-dev-zone-demand"
  alerts_topic_arn     = "arn:aws:sns:us-east-1:000000000000:nyc-taxi-mlops-dev-alerts"
}

run "new_months_in_raw_yellow_reach_the_router" {
  command = plan

  assert {
    condition = jsondecode(aws_cloudwatch_event_rule.new_month.event_pattern) == {
      source      = ["aws.s3"]
      detail-type = ["Object Created"]
      detail = {
        bucket = { name = ["nyc-taxi-mlops-dev-000000000000-data"] }
        object = { key = [{ prefix = "raw/yellow/" }] }
      }
    }
    error_message = "only objects created under raw/yellow/ in the data bucket may start continuous training"
  }

  assert {
    condition     = aws_lambda_function.router.handler == "ct_router.handler" && aws_lambda_function.router.role == var.router_role_arn
    error_message = "the rule's target runs ct_router.handler as the router role"
  }

  assert {
    condition     = aws_lambda_function.router.environment[0].variables["DATA_BUCKET"] == var.data_bucket_name
    error_message = "the router must check events against the data bucket"
  }

  assert {
    condition     = aws_lambda_permission.events.principal == "events.amazonaws.com" && aws_lambda_permission.events.function_name == var.router_function_name
    error_message = "only EventBridge (this rule) may invoke the router"
  }
}

run "flow_processes_then_starts_the_pipeline" {
  command = plan

  assert {
    condition     = aws_sfn_state_machine.flow.type == "STANDARD" && aws_sfn_state_machine.flow.role_arn == var.flow_role_arn
    error_message = "a standard workflow (named executions, the idempotency key) running as the flow role"
  }

  assert {
    condition     = jsondecode(aws_sfn_state_machine.flow.definition).StartAt == "ProcessMonths"
    error_message = "the flow starts with the Glue step"
  }

  assert {
    condition     = jsondecode(aws_sfn_state_machine.flow.definition).States.ProcessMonths.Resource == "arn:aws:states:::glue:startJobRun.sync" && jsondecode(aws_sfn_state_machine.flow.definition).States.ProcessMonths.Arguments.JobName == "nyc-taxi-mlops-dev-zone-hourly"
    error_message = "Glue runs synchronously, the zone_hourly job"
  }

  assert {
    condition     = jsondecode(aws_sfn_state_machine.flow.definition).States.ProcessMonths.Next == "PipelineNeeded" && contains(keys(jsondecode(aws_sfn_state_machine.flow.definition).States), "StartPipeline")
    error_message = "after Glue the flow decides whether to start the pipeline"
  }

  assert {
    condition     = jsondecode(aws_sfn_state_machine.flow.definition).States.StartPipeline.Arguments.PipelineName == "nyc-taxi-mlops-dev-zone-demand"
    error_message = "the flow starts the project's pipeline"
  }

  assert {
    condition     = [for p in jsondecode(aws_sfn_state_machine.flow.definition).States.StartPipeline.Arguments.PipelineParameters : p.Name] == ["TrainMonth", "TestMonth"]
    error_message = "the pipeline gets the months the rule computed, and nothing else"
  }

  assert {
    condition     = can(regex("continuous-training-test-month-", jsondecode(aws_sfn_state_machine.flow.definition).States.StartPipeline.Arguments.ClientRequestToken))
    error_message = "the pipeline start is idempotent per month (ClientRequestToken)"
  }

  assert {
    condition     = length([for name, s in jsondecode(aws_sfn_state_machine.flow.definition).States : name if can(regex("(?i)approve|deploy|endpoint", try(s.Resource, "")))]) == 0
    error_message = "the flow must never approve a model or touch an endpoint"
  }
}

run "failures_alarm_to_the_alerts_topic" {
  command = plan

  assert {
    condition     = aws_cloudwatch_metric_alarm.flow_failed.namespace == "AWS/States" && aws_cloudwatch_metric_alarm.flow_failed.metric_name == "ExecutionsFailed" && aws_cloudwatch_metric_alarm.flow_failed.alarm_actions == toset([var.alerts_topic_arn])
    error_message = "a failed flow (Glue, pipeline start, pipeline error) must email the alerts topic"
  }

  assert {
    condition     = aws_cloudwatch_metric_alarm.router_errors.dimensions == tomap({ FunctionName = "nyc-taxi-mlops-dev-ct-router" }) && aws_cloudwatch_metric_alarm.router_errors.alarm_actions == toset([var.alerts_topic_arn])
    error_message = "a failing router must email the alerts topic"
  }
}
