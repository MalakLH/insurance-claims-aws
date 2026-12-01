# Insurance Claims Automation — AWS Learner Lab Guide

Daily startup, credential management and shutdown instructions for both teammates.

## 1. Development environment

Use Windows, Git Bash and VS Code. The project uses Python 3.13, uv, AWS CLI v2, Node.js, AWS CDK v2, Git, Docker Desktop and optional local Ollama (`qwen3:4b`). No WSL setup is required.

Each teammate uses their own Learner Lab account and credentials. Use `us-east-1` for development and the final integrated deployment. Never share credentials or hardcode account IDs in source code.

## 2. First-time AWS configuration (once per computer)

1. Open AWS Academy Learner Lab and click **Start Lab**. Wait for the ready indicator.
2. Open **AWS Details → AWS CLI → Show** and locate the temporary credentials.
3. In Git Bash, open the local credentials file:

```bash
mkdir -p ~/.aws
notepad.exe "$(cygpath -w "$HOME/.aws/credentials")"
```

Preserve existing profiles. Add the following section (replace placeholders locally):

```ini
[learner-lab]
aws_access_key_id=YOUR_ACCESS_KEY
aws_secret_access_key=YOUR_SECRET_KEY
aws_session_token=YOUR_SESSION_TOKEN
```

Save the file as `credentials`, not `credentials.txt`. Keep it outside the repository.

Configure the profile once:

```bash
aws configure set region us-east-1 --profile learner-lab
aws configure set output json --profile learner-lab
aws sts get-caller-identity --profile learner-lab
```

Verify that the returned account is your own Learner Lab account.

## 3. Daily startup checklist

- [ ] Open Git Bash in the project repository.
- [ ] Check `git status` and synchronize with GitHub when safe; do not overwrite uncommitted work.
- [ ] Run `uv sync` once the project has a `pyproject.toml` and lockfile.
- [ ] Start Learner Lab only if AWS access is needed.
- [ ] Refresh temporary credentials if expired or changed.
- [ ] Select the correct AWS profile and verify identity before deploying.
- [ ] Start Docker Desktop or Ollama only if the current task needs them.

In every new Git Bash session that needs AWS:

```bash
# Clear stale environment credentials that could override the named profile.
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_SECURITY_TOKEN
export AWS_PROFILE=learner-lab
export AWS_DEFAULT_REGION=us-east-1
export AWS_REGION=us-east-1
export AWS_PAGER=""

aws sts get-caller-identity
aws configure list
```

Check the account and region before any deployment. Do not publish credential values or unredacted account identity output. The exports apply only to the current shell; repeat them in a new terminal.

## 4. Refreshing expired credentials

Learner Lab issues temporary credentials. They can expire during work or change when a new session starts. Closing a browser tab or terminal does not necessarily end the lab.

If you see `ExpiredToken`, `InvalidClientTokenId` or an authentication error:

1. Check that the lab is active; start it if necessary.
2. Open **AWS Details → AWS CLI → Show** again.
3. Open `~/.aws/credentials` using the Notepad command above.
4. Replace all three values under `[learner-lab]`. Do not append a duplicate profile or overwrite `[default]`.
5. Save, select the profile as in section 3 and run `aws sts get-caller-identity` again.

No reinstall, new virtual environment or CDK reinitialization is needed. If `AccessDenied` persists with valid credentials, check Learner Lab restrictions instead of repeatedly refreshing credentials.

## 5. Working offline

| Task | Active lab needed? |
|---|---|
| Python code, Git, local unit tests | No |
| Synthetic PDF generation | No |
| Local Ollama and Streamlit development | No |
| Asset-free CDK synthesis without AWS lookups | Usually no |
| CloudFormation deployment | Yes |
| S3, DynamoDB, Textract and SageMaker integration tests | Yes |

Use `uv run pytest` for local tests once pytest is configured. Run cloud integration tests only when intended, with the correct account selected.

## 6. Learner Lab project rules

- Reuse the existing `LabRole`; do not modify Academy-managed resources.
- Do not run standard `cdk bootstrap`; use the project's adapted synthesis and CloudFormation deployment procedure.
- Bedrock and Bedrock Guardrails listing requests were denied in the audited account. Use the agreed Python/Pydantic and optional local Ollama alternatives.
- SageMaker listing checks succeeded, but creation and inference permissions still need verification. Use only permitted instance types and monitor costs.
- Develop independently in two accounts; integrate into one designated demo account using reproducible code and approved model artifact transfer, subject to course rules.

## 7. End-of-work checklist

- [ ] Save changes, run relevant tests, commit and push safe changes.
- [ ] Check for running training jobs and endpoints in your account.
- [ ] Stop or delete unnecessary billable resources according to the project cleanup procedure; preserve needed model artifacts and data first.
- [ ] Check remaining Learner Lab credits.
- [ ] Click **End Lab** when finished with AWS work.
- [ ] Optionally run `unset AWS_PROFILE AWS_DEFAULT_REGION AWS_REGION AWS_PAGER` in Git Bash.

Ending a lab session is not the same as resetting it. Project resources generally persist between sessions, subject to Academy policies and resource-specific behavior. Ending the session does not guarantee that every billable resource stops. Do not click **Reset Lab** unless you intend to erase the environment. Credits do not replenish merely by restarting a session.

## 8. Troubleshooting

| Symptom | Action |
|---|---|
| `uv: command not found` | Restart Git Bash and VS Code after installation; verify Windows PATH. |
| `Unable to locate credentials` | Check the named profile and credentials file location. |
| `ExpiredToken` | Refresh all three temporary credential values. |
| Wrong account returned by STS | Stop; clear stale environment credentials and select the correct profile. |
| `AccessDenied` | Verify identity, region and permitted operations; do not bypass lab restrictions. |
| Docker daemon unavailable | Start Docker Desktop only if needed. |
| Ollama unavailable | Start the local Ollama service only if needed. |

## Security reminder

Never commit AWS access keys, secret keys, session tokens, `.env` files containing secrets or local credential files. Never paste them into chat or send them to your teammate. Use synthetic claim data for development and demonstrations.
