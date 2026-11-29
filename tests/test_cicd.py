"""CI/CD wiring: workflows, the shared OIDC action, and the Terraform trust.

Parses the workflow YAML and checks what matters for security and for the
three flows: triggers and guards, each job's GitHub environment and the role
it assumes (matching the trust in terraform/modules/iam), no artifacts, the
expired-sandbox message, and run_pipeline.py's job summary.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_pipeline as RP

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
IAM = (ROOT / "terraform" / "modules" / "iam" / "main.tf").read_text(encoding="utf-8")


def load(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads the key `on` as True
    return data


def only_job(workflow):
    (job,) = workflow["jobs"].values()
    return job


def oidc_step(job):
    (step,) = [s for s in job["steps"] if s.get("uses") == "./.github/actions/aws-oidc"]
    return step


def terraform_trust():
    """{workflow role suffix: GitHub environment} from the Terraform code."""
    envs = dict(re.findall(r'^\s*(\w+)\s*=\s*"([\w-]+)"\s*$', IAM.split("github_environments = {", 1)[1].split("}", 1)[0], re.M))
    roles = {}
    for key, suffix in (("plan", "github-actions"), ("pipeline", "github-pipeline"), ("apply", "github-apply")):
        assert f'name               = "${{var.project_name}}-{suffix}"' in IAM
        assert f'data.aws_iam_policy_document.github_assume["{key}"].json' in IAM
        roles[suffix] = envs[key]
    return roles


@pytest.mark.parametrize("name,environment,role", [
    ("terraform-plan.yml", "terraform-plan", "github-actions"),
    ("run-pipeline.yml", "pipeline", "github-pipeline"),
    ("terraform-apply.yml", "terraform-apply", "github-apply"),
])
def test_each_workflow_uses_the_environment_its_role_trusts(name, environment, role):
    job = only_job(load(name))
    assert job["environment"] == environment
    assert oidc_step(job)["with"]["role"] == role
    assert terraform_trust()[role] == environment  # the trust in terraform/modules/iam
    # the role trusts exactly the subject GitHub issues for this job
    assert trusted_subject(environment) == f"{OBSERVED_PREFIX}:environment:{environment}"


# The subject prefix GitHub issues for this repository (immutable format with
# owner and repo IDs), as seen in CloudTrail for the failed Run Pipeline
# assume-role on 2026-11-29 and returned by
# gh api repos/kolade86/nyc-taxi-mlops-sagemaker/actions/oidc/customization/sub
OBSERVED_PREFIX = "repo:kolade86@89594848/nyc-taxi-mlops-sagemaker@1475998300"


def variable_default(name):
    text = (ROOT / "terraform" / "environments" / "dev" / "variables.tf").read_text(encoding="utf-8")
    block = text.split(f'variable "{name}" {{', 1)[1].split("\n}", 1)[0]
    return re.search(r'default\s*=\s*"([^"]+)"', block).group(1)


def trusted_subject(environment):
    """Rebuild the trust policy's sub value the way terraform/modules/iam does."""
    assert 'values   = ["${local.github_subject_prefix}:environment:${each.value}"]' in IAM
    assert 'test     = "StringEquals"' in IAM  # exact match, no wildcards
    assert ('github_subject_prefix = "repo:${local.github_owner}@${var.github_owner_id}/'
            '${local.github_repo_name}@${var.github_repo_id}"') in IAM
    owner, repo = variable_default("github_repo").split("/")
    prefix = f"repo:{owner}@{variable_default('github_owner_id')}/{repo}@{variable_default('github_repo_id')}"
    return f"{prefix}:environment:{environment}"


def test_trust_has_no_wildcards_or_name_only_subjects():
    trust = IAM.split('data "aws_iam_policy_document" "github_assume" {', 1)[1].split("\n}\n", 1)[0]
    assert "StringLike" not in trust and "*" not in trust
    assert ":${var.github_repo}:" not in trust  # never the name-only (recyclable) form


@pytest.mark.parametrize("name", ["terraform-plan.yml", "run-pipeline.yml", "terraform-apply.yml"])
def test_oidc_permissions_and_no_artifacts(name):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    wf = load(name)
    assert wf["permissions"] == {"contents": "read", "id-token": "write"}
    assert "upload-artifact" not in text  # plans are never kept as artifacts
    with_ = oidc_step(only_job(wf))["with"]
    assert with_["account-id"] == "${{ vars.AWS_ACCOUNT_ID }}" and with_["project"] == "${{ vars.PROJECT_NAME }}"


def test_plan_runs_after_checks_on_same_repo_pull_requests_only():
    wf = load("terraform-plan.yml")
    checks = load("terraform-checks.yml")
    assert wf["on"] == {"workflow_run": {"workflows": [checks["name"]], "types": ["completed"]}}
    job = only_job(wf)
    guard = " ".join(job["if"].split())
    assert "github.event.workflow_run.conclusion == 'success'" in guard
    assert "github.event.workflow_run.head_repository.full_name == github.repository" in guard  # no forks
    assert "github.event.workflow_run.event == 'pull_request'" in guard
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "${{ github.event.workflow_run.head_sha }}"
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert "GITHUB_STEP_SUMMARY" in run and "terraform plan" in run
    assert "terraform apply" not in run
    assert '-backend-config="bucket=${PROJECT}-${ACCOUNT_ID}-terraform-state"' in run


def test_pipeline_runs_on_main_changes_and_passes_the_commit():
    wf = load("run-pipeline.yml")
    assert wf["on"]["push"] == {"branches": ["main"], "paths": ["src/pipeline/**", "config/**", "scripts/run_pipeline.py"]}
    assert "workflow_dispatch" in wf["on"]
    job = only_job(wf)
    assert job["if"] == "github.ref == 'refs/heads/main'"
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert 'scripts/run_pipeline.py --git-sha "${GITHUB_SHA}"' in run
    assert "--wait" not in run  # doesn't wait for the execution


def test_apply_is_manual_typed_from_main_and_applies_its_own_plan():
    wf = load("terraform-apply.yml")
    assert list(wf["on"]) == ["workflow_dispatch"]
    assert "confirm" in wf["on"]["workflow_dispatch"]["inputs"]
    job = only_job(wf)
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert '"${{ github.event.inputs.confirm }}" != "apply"' in run
    assert '"${GITHUB_REF}" != "refs/heads/main"' in run
    assert any(s.get("with", {}).get("ref") == "main" for s in job["steps"])
    assert "-out=tfplan" in run and "-auto-approve tfplan" in run
    assert wf["concurrency"] == {"group": "terraform-apply", "cancel-in-progress": False}


def test_assume_role_failure_names_the_expired_sandbox():
    action = yaml.safe_load((ROOT / ".github" / "actions" / "aws-oidc" / "action.yml").read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in action["runs"]["steps"]}
    assume = next(s for s in action["runs"]["steps"] if s.get("id") == "assume")
    assert assume["continue-on-error"] is True and assume["uses"].startswith("aws-actions/configure-aws-credentials@")
    explain = steps["Explain an assume-role failure"]
    assert explain["if"] == "steps.assume.outcome == 'failure'"
    assert "AWS_ACCOUNT_ID" in explain["run"] and "may be from an expired sandbox" in explain["run"]
    assert "exit 1" in explain["run"]


def test_run_pipeline_job_summary(tmp_path, monkeypatch):
    arn = "arn:aws:sagemaker:us-east-1:000000000000:pipeline/nyc-taxi-mlops-dev-zone-demand/execution/abc123xyz"
    args = SimpleNamespace(region="us-east-1", pipeline_name="nyc-taxi-mlops-dev-zone-demand", git_sha="deadbeef",
                           train_month="2026-08", test_month="2026-09", mlflow_tracking_arn="none")
    text = RP.github_summary(arn, args)
    assert "`abc123xyz`" in text and arn in text and "deadbeef" in text
    assert "https://us-east-1.console.aws.amazon.com/sagemaker/home?region=us-east-1#/pipelines" in text
    assert "MLflow: off" in text

    summary = tmp_path / "summary.md"
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    RP.write_github_summary(arn, args)  # outside GitHub Actions: no file written
    assert not summary.exists()
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    RP.write_github_summary(arn, args)
    assert arn in summary.read_text()


def test_assume_role_failure_shows_how_to_check_the_sub_claim():
    action = yaml.safe_load((ROOT / ".github" / "actions" / "aws-oidc" / "action.yml").read_text(encoding="utf-8"))
    explain = next(s for s in action["runs"]["steps"] if s["name"] == "Explain an assume-role failure")
    run = explain["run"]
    assert "AttributeKey=EventName,AttributeValue=AssumeRoleWithWebIdentity" in run
    assert "userName" in run  # the sub AWS received
    assert "output github_oidc_subjects" in run and "sub_claim_prefix" in run
    assert explain["env"]["REGION"] == "${{ inputs.region }}"
