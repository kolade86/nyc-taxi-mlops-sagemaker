# Partial backend configuration: the bucket name contains the AWS account ID
# (<project>-<account-id>-terraform-state), and the sandbox account changes
# every session, so it is not hardcoded here. bootstrap-backend.sh writes it
# to backend.hcl (ignored by Git) and runs:
#   terraform init -reconfigure -backend-config=backend.hcl
# CI builds the same name from the AWS_ACCOUNT_ID and PROJECT_NAME repo
# variables.
terraform {
  backend "s3" {
    key     = "dev/terraform.tfstate"
    region  = "us-east-1"
    encrypt = true
    # Locking with a lock file next to the state (dev/terraform.tfstate.tflock)
    # instead of a DynamoDB table
    use_lockfile = true
  }
}
