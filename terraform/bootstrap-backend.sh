#!/usr/bin/env bash
# Bootstrap the Terraform backend for a fresh (sandbox) AWS account.
#
# - Creates <project>-<account-id>-terraform-state if it is missing, with
#   versioning, SSE-S3 and all public access blocked. The account ID in the
#   name means each new sandbox gets its own bucket, never an old one's.
# - Writes environments/dev/backend.hcl (bucket + region; ignored by Git),
#   because backend.tf deliberately leaves the bucket out.
# - Runs terraform init -reconfigure -backend-config=backend.hcl.
#
# State locking uses a lock file in the same bucket (use_lockfile = true in
# backend.tf), so no DynamoDB table is created.
#
# Safe to re-run: an existing bucket owned by this account is kept and its
# settings re-applied.
#
# Usage: ./bootstrap-backend.sh
#   PROJECT_NAME  default: nyc-taxi-mlops
#   AWS_REGION    default: us-east-1
#   ASSUME_YES=1  skip the account confirmation prompt

set -euo pipefail

PROJECT_NAME="${PROJECT_NAME:-nyc-taxi-mlops}"
AWS_REGION="${AWS_REGION:-us-east-1}"
ENVIRONMENT="dev"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="${SCRIPT_DIR}/environments/${ENVIRONMENT}"

# tr -d '\r': the AWS CLI on Windows (Git Bash) can end output with CRLF
AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text | tr -d '\r')"
CALLER_ARN="$(aws sts get-caller-identity --query Arn --output text | tr -d '\r')"
BUCKET_NAME="${PROJECT_NAME}-${AWS_ACCOUNT_ID}-terraform-state"

echo "=========================================="
echo " Terraform backend bootstrap"
echo "=========================================="
echo " Account : ${AWS_ACCOUNT_ID}"
echo " Caller  : ${CALLER_ARN}"
echo " Region  : ${AWS_REGION}"
echo " Project : ${PROJECT_NAME}"
echo " Bucket  : ${BUCKET_NAME}"
echo "=========================================="

if [ -t 0 ] && [ "${ASSUME_YES:-0}" != "1" ]; then
  read -r -p "Is this the sandbox account you expect? [y/N] " answer
  case "${answer}" in
    [yY] | [yY][eE][sS]) ;;
    *) echo "Aborted."; exit 1 ;;
  esac
fi

# 1. State bucket: create only if missing; refuse if someone else owns it
if aws s3api head-bucket --bucket "${BUCKET_NAME}" \
     --expected-bucket-owner "${AWS_ACCOUNT_ID}" > /dev/null 2>&1; then
  echo "Bucket already exists and belongs to this account: keeping it"
else
  # head-bucket says 404 for a missing bucket, 403 for one we cannot use
  if head_err="$(aws s3api head-bucket --bucket "${BUCKET_NAME}" 2>&1)"; then
    head_err="exists"
  fi
  if [[ "${head_err}" == *"404"* || "${head_err}" == *"Not Found"* ]]; then
    echo "Creating bucket ${BUCKET_NAME}..."
    if [ "${AWS_REGION}" = "us-east-1" ]; then
      # us-east-1 rejects an explicit LocationConstraint
      aws s3api create-bucket --bucket "${BUCKET_NAME}" --region "${AWS_REGION}" > /dev/null
    else
      aws s3api create-bucket --bucket "${BUCKET_NAME}" --region "${AWS_REGION}" \
        --create-bucket-configuration "LocationConstraint=${AWS_REGION}" > /dev/null
    fi
    aws s3api wait bucket-exists --bucket "${BUCKET_NAME}"
    echo "Bucket created"
  else
    echo "ERROR: bucket ${BUCKET_NAME} exists but is not owned by account ${AWS_ACCOUNT_ID}," >&2
    echo "or this identity cannot access it:" >&2
    echo "${head_err}" >&2
    exit 1
  fi
fi

# 2. Settings, re-applied on every run (all idempotent)
aws s3api put-bucket-versioning --bucket "${BUCKET_NAME}" \
  --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket "${BUCKET_NAME}" \
  --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3api put-public-access-block --bucket "${BUCKET_NAME}" \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
echo "Versioning, SSE-S3 and public access block applied"

# 3. backend.hcl for this account (ignored by Git)
cat > "${TF_DIR}/backend.hcl" << HCL
# Written by bootstrap-backend.sh for account ${AWS_ACCOUNT_ID}. Not in Git.
bucket = "${BUCKET_NAME}"
region = "${AWS_REGION}"
HCL
echo "Wrote terraform/environments/${ENVIRONMENT}/backend.hcl"

# 4. Initialise Terraform against the bucket
echo "Running terraform init in terraform/environments/${ENVIRONMENT}..."
(cd "${TF_DIR}" && terraform init -reconfigure -backend-config=backend.hcl)

cat << NEXT

==========================================
 Backend ready. Next steps:
==========================================
 1. cd terraform/environments/${ENVIRONMENT}
    terraform apply
    (the first apply runs from your laptop: it creates the GitHub OIDC
    role that CI uses afterwards)
 2. Point GitHub Actions at this sandbox:
    Settings > Secrets and variables > Actions > Variables
    AWS_ACCOUNT_ID = ${AWS_ACCOUNT_ID}
    (or: gh variable set AWS_ACCOUNT_ID --body ${AWS_ACCOUNT_ID})
NEXT
