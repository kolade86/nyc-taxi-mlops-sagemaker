# Runbook

Operational notes for the sandbox. The per-session setup steps are in the
README ("Per-session start-up"); this file covers things you look at or clean
up along the way.

## SageMaker Studio (viewing only)

**What it's for:** looking at what the project created. Studio is not part of
the project's workflow: nothing is built, trained, approved or deployed from
it. Everything it shows comes from Terraform and the scripts:
- pipelines and their executions;
- the model registry (`<project>-dev-zone-demand`);
- the MLflow App;
- the endpoint;
- the S3 buckets.

**Where it comes from:** the sandbox creates its own Studio domain at the
start of each session, and this project doesn't create one. Checked read-only
on 2026-11-29:
- **The domain:** `Test-SageMaker-Studio-Domain`, with IAM auth and one user
  profile, `CloudUser`. It's created by the sandbox's own CloudFormation (its
  execution role is named `cfst-…-SageMakerExecutionRole-…`).
- **Can't create our own:** `sagemaker:CreateDomain` is an explicit deny for
  the sandbox user (service control policy), so Terraform couldn't create one.
  The account also has no default VPC.

So Studio isn't in Terraform. Open the sandbox's domain as `CloudUser`.

### Open Studio

```bash
# The sandbox's domain (by its exact name)
DOMAIN_ID=$(aws sagemaker list-domains \
  --query "Domains[?DomainName=='Test-SageMaker-Studio-Domain' && Status=='InService'].DomainId | [0]" \
  --output text)
echo "${DOMAIN_ID}"   # d-xxxxxxxxxxxx; "None" means the sandbox didn't create it this time

# A one-time sign-in URL: open it within 5 minutes; the session lasts up to 12 hours
aws sagemaker create-presigned-domain-url \
  --domain-id "${DOMAIN_ID}" \
  --user-profile-name CloudUser \
  --expires-in-seconds 300 \
  --session-expiration-duration-in-seconds 43200 \
  --query AuthorizedUrl --output text
```

- **The URL is a credential:** paste it into a browser, don't share or commit
  it.
- **The console route:** SageMaker AI console > Domains >
  `Test-SageMaker-Studio-Domain` > User profiles > `CloudUser` > Launch >
  Studio.

**What to look at:**

| In Studio | What it shows |
|---|---|
| Pipelines > `<project>-dev-zone-demand` | executions, the step graph, each step's status and logs |
| Models > Registered models > `<project>-dev-zone-demand` | versions, approval status, the `evaluation.json` metrics, `git_sha` and `mlflow_run_id` metadata |
| Applications > MLflow > `<project>-dev-mlflow` | one run per pipeline execution (params, metrics, `evaluation.json`) |
| Deployments > Endpoints > `<project>-dev-zone-demand` | the endpoint, its config, data capture |

**Keep it to viewing:**
- **Studio's role isn't ours:** it runs with the sandbox's execution role,
  not one of this project's scoped roles, so it may be able to change things.
- **Make changes the normal way:** approve with `scripts/approve_model.py`
  (the human gate), and change infrastructure through Terraform and pull
  requests.
- **Don't start apps:** if you open a notebook or a JupyterLab or Code Editor
  space, that starts an app on an instance, which costs money until it's
  stopped. Stop it when you're done (Studio > Running instances).

### Deleting a domain (for reference)

The sandbox's domain is the sandbox's: don't delete it, it goes when the
sandbox is wiped. If you ever have to remove a domain elsewhere, SageMaker
refuses to delete a domain that still has things in it. The order is:

1. **Delete every app**, in every user profile and space, and wait until each
   is `Deleted`.
2. **Delete the spaces.**
3. **Delete the user profiles.**
4. **Delete the domain.** `RetentionPolicy` decides whether its home EFS
   volume is kept (`Retain`, the default) or deleted (`Delete`).

```bash
# 1. apps (repeat for each; list first)
aws sagemaker list-apps --domain-id-equals "${DOMAIN_ID}" \
  --query 'Apps[?Status!=`Deleted`].{type:AppType,name:AppName,user:UserProfileName,space:SpaceName,status:Status}' --output table
aws sagemaker delete-app --domain-id "${DOMAIN_ID}" --app-type <AppType> --app-name <AppName> \
  --space-name <SpaceName>            # or: --user-profile-name <UserProfileName>
# 2. spaces
aws sagemaker list-spaces --domain-id-equals "${DOMAIN_ID}" --query 'Spaces[].SpaceName' --output text
aws sagemaker delete-space --domain-id "${DOMAIN_ID}" --space-name <SpaceName>
# 3. user profiles
aws sagemaker delete-user-profile --domain-id "${DOMAIN_ID}" --user-profile-name <UserProfileName>
# 4. the domain
aws sagemaker delete-domain --domain-id "${DOMAIN_ID}" --retention-policy HomeEfsFileSystem=Delete
```
