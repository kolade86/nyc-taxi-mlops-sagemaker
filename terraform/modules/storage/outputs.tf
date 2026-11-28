output "data_bucket_name" {
  description = "Name of the data bucket (raw/, processed/)"
  value       = aws_s3_bucket.this["data"].id
}

output "data_bucket_arn" {
  description = "ARN of the data bucket"
  value       = aws_s3_bucket.this["data"].arn
}

output "artifacts_bucket_name" {
  description = "Name of the artifacts bucket (models, pipeline outputs, monitoring captures)"
  value       = aws_s3_bucket.this["artifacts"].id
}

output "artifacts_bucket_arn" {
  description = "ARN of the artifacts bucket"
  value       = aws_s3_bucket.this["artifacts"].arn
}
