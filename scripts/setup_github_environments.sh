#!/usr/bin/env bash
# One-time GitHub setup for the CI/CD roles (not AWS; run it yourself).
#
# Each AWS role trusts exactly one GitHub environment of this repo:
#   terraform-plan  -> <project>-github-actions   (terraform-plan.yml)
#   pipeline        -> <project>-github-pipeline  (run-pipeline.yml)
#   terraform-apply -> <project>-github-apply     (terraform-apply.yml)
#
# GitHub creates an environment the first time a job uses it, but without
# rules. This script restricts all three to the main branch, so a workflow
# added on another branch can't use them (and so can't get the roles), and
# makes every apply wait for your approval. The workflows that use them run
# from main: terraform-plan via workflow_run (always main's context), the
# other two on main only.
#
#   ./scripts/setup_github_environments.sh [owner/repo] [reviewer-login]
# Defaults: the current gh repo, and you (gh api user).
set -euo pipefail

GH="${GH:-gh}"
REPO="${1:-$("$GH" repo view --json nameWithOwner -q .nameWithOwner)}"
REVIEWER="${2:-$("$GH" api user -q .login)}"
REVIEWER_ID="$("$GH" api "users/${REVIEWER}" -q .id)"

main_only() {
  local env="$1" reviewers="$2"
  local body='{"deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}'
  if [ -n "${reviewers}" ]; then
    body="${body}, \"reviewers\": [{\"type\": \"User\", \"id\": ${REVIEWER_ID}}]"
    echo "Environment ${env}: main only, required reviewer ${REVIEWER}"
  else
    echo "Environment ${env}: main only"
  fi
  printf '%s}\n' "${body}" | "$GH" api -X PUT "repos/${REPO}/environments/${env}" --input - > /dev/null
  # Ignore "already exists" on re-runs
  "$GH" api -X POST "repos/${REPO}/environments/${env}/deployment-branch-policies" \
    -f name=main -f type=branch > /dev/null 2>&1 || true
}

main_only terraform-plan ""
main_only pipeline ""
main_only terraform-apply "yes"

echo "Done. Also set the alert email secret used by plan/apply:"
echo "  gh secret set ALERT_EMAIL --repo ${REPO}"
