# Two buckets:
#   data      - raw/ (NYC TLC trip files as downloaded) and processed/
#               (Glue output: trips per pickup zone per hour)
#   artifacts - models, pipeline outputs, data captures, drift reports
#
# S3 prefixes need no resources; the IAM module scopes access to them.

locals {
  buckets = {
    data      = "${var.project_name}-${var.environment}-${var.account_id}-data"
    artifacts = "${var.project_name}-${var.environment}-${var.account_id}-artifacts"
  }
}

resource "aws_s3_bucket" "this" {
  for_each = local.buckets

  bucket = each.value

  # force_destroy lets terraform destroy delete non-empty buckets. Acceptable
  # here because the Pluralsight sandbox is wiped after each session anyway;
  # everything in these buckets can be rebuilt from code and public data.
  force_destroy = true
}

resource "aws_s3_bucket_versioning" "this" {
  for_each = aws_s3_bucket.this

  bucket = each.value.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "this" {
  for_each = aws_s3_bucket.this

  bucket = each.value.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "this" {
  for_each = aws_s3_bucket.this

  bucket = each.value.id

  block_public_acls       = true
  ignore_public_acls      = true
  block_public_policy     = true
  restrict_public_buckets = true
}

# Continuous training: every object created in the data bucket is sent to
# EventBridge, where a rule picks out raw/yellow/ uploads (modules/ct). The
# bucket keeps no other notification configuration.
resource "aws_s3_bucket_notification" "data" {
  bucket      = aws_s3_bucket.this["data"].id
  eventbridge = true
}
