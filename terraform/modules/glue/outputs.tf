output "zone_hourly_job_name" {
  description = "Name of the zone_hourly Glue job (for aws glue start-job-run)"
  value       = aws_glue_job.zone_hourly.name
}

output "zone_hourly_script_s3_uri" {
  description = "S3 URI of the uploaded job script"
  value       = "s3://${var.artifacts_bucket_name}/${aws_s3_object.zone_hourly_script.key}"
}
