# Insurance Claims Automation — AWS Learner Lab Guide

Development environment initialization, daily startup, credential management, infrastructure discovery, security and shutdown instructions for both teammates.

## 1. Development environment

The recommended development environment is Windows, Git Bash and VS Code.

### Required tools

| Tool | Purpose |
|---|---|
| Python 3.13 | Application development |
| uv | Dependency and virtual environment management |
| Git | Version control and collaboration |
| AWS CLI v2 | AWS resource management and verification |
| Node.js | AWS CDK CLI runtime |
| AWS CDK v2 | Infrastructure as code |
| VS Code | Development environment |

### Optional tools

| Tool | Purpose |
|---|---|
| Docker Desktop | Container development and testing |
| Ollama (`qwen3:4b`) | Local generative AI functionality |
| Streamlit | Local application and review interface |

No WSL or Kubernetes setup is required for this project.

Each teammate uses their own AWS Academy Learner Lab account and credentials. Use `us-east-1` for development and the final integrated deployment.

Never share AWS credentials or hardcode account IDs, resource names or secrets in source code.

## 2. First-time AWS configuration

This configuration is required once per computer.

### 2.1. Start Learner Lab

1. Open AWS Academy Learner Lab.
2. Click **Start Lab**.
3. Wait for the ready indicator.
4. Open **AWS Details → AWS CLI → Show**.
5. Locate the temporary AWS credentials.

### 2.2. Configure the local AWS credentials file

In Git Bash:

```bash
mkdir -p ~/.aws

notepad.exe "$(cygpath -w "$HOME/.aws/credentials")"
```

Preserve any existing AWS profiles.

Add the following section, replacing the placeholders locally:

```ini
[learner-lab]
aws_access_key_id=YOUR_ACCESS_KEY
aws_secret_access_key=YOUR_SECRET_KEY
aws_session_token=YOUR_SESSION_TOKEN
```

Save the file as `credentials`, not `credentials.txt`.

The credentials file must remain outside the Git repository.

### 2.3. Configure the named AWS profile

```bash
aws configure set region us-east-1 --profile learner-lab

aws configure set output json --profile learner-lab
```

Verify authentication:

```bash
aws sts get-caller-identity --profile learner-lab
```

Verify that the returned account belongs to your own Learner Lab environment.

Do not publish unredacted account identity output.

### 2.4. Clone and initialize the project

Clone the shared GitHub repository if it is not already available locally.

Navigate to the repository root and run:

```bash
source scripts/start_session.sh --offline
```

The script creates or synchronizes the project's virtual environment using the committed dependency lockfile.

Manual virtual environment creation is not required during normal daily development.

## 3. Daily development session initialization

Development session initialization is automated through:

```text
scripts/start_session.sh
```

The script supports AWS development mode and offline development mode.

### 3.1. AWS development mode

Use this mode when working with AWS infrastructure, cloud integration tests or deployed application components.

1. Start AWS Academy Learner Lab.
2. Refresh temporary credentials if they have expired or changed.
3. Open Git Bash in the project repository.
4. Run:

```bash
source scripts/start_session.sh
```

Alternatively:

```bash
source scripts/start_session.sh --aws
```

Both commands perform the same initialization.

### 3.2. Automated initialization procedure

The startup script performs the following operations:

1. Checks required development tools.
2. Inspects the current Git branch and working tree.
3. Synchronizes the repository when safe.
4. Synchronizes Python dependencies using the committed lockfile.
5. Configures uv to use file copying instead of hardlinks.
6. Activates the project virtual environment.
7. Clears stale AWS environment credentials.
8. Selects the `learner-lab` profile.
9. Configures the `us-east-1` region.
10. Validates AWS authentication through STS.
11. Retrieves the current AWS account ID.
12. Retrieves the existing `LabRole`.
13. Discovers completed CloudFormation stacks.
14. Retrieves deployed foundation resources when available.
15. Recovers the deployed document Lambda artifact configuration when available.
16. Verifies the versioned deployment artifact in S3.
17. Runs Ruff checks.
18. Lists CDK stacks when the application configuration permits it.
19. Displays the development session summary.

The script does not create, update or delete AWS resources.

### 3.3. Infrastructure discovery

The startup script supports different deployment stages.

| Infrastructure state | Initialization behavior |
|---|---|
| No project stacks deployed | Configures AWS authentication and LabRole |
| Foundation stack deployed | Retrieves the S3 bucket and DynamoDB table |
| Foundation and compute stacks deployed | Retrieves resources and the versioned Lambda deployment artifact |
| Invalid or inaccessible resource configuration | Stops and reports the error |

This allows both teammates to use the same script independently, even when their AWS environments are at different deployment stages.

The script discovers existing resources. It does not automatically deploy missing infrastructure.

### 3.4. Offline development mode

Use offline mode for tasks that do not require AWS access.

```bash
source scripts/start_session.sh --offline
```

Offline mode:

- Checks local development tools.
- Synchronizes Git when safe.
- Synchronizes Python dependencies.
- Activates the virtual environment.
- Clears previously exported AWS session variables.
- Runs Ruff checks.
- Skips AWS authentication and infrastructure discovery.

An active Learner Lab session is not required.

Internet access may still be necessary for Git synchronization and dependency downloads.

Offline mode skips AWS initialization but does not enforce a network restriction or prevent other commands from accessing AWS credentials.

### 3.5. Why the script must be sourced

Always execute the script using:

```bash
source scripts/start_session.sh
```

Do not use:

```bash
bash scripts/start_session.sh
```

Running a script with `bash` creates a child shell. Environment variables and virtual environment activation performed in that child shell are not retained by the current terminal.

Using `source` executes the script in the current shell, allowing subsequent AWS, Python and CDK commands to reuse the initialized environment.

Run the startup script again whenever opening a new terminal that requires the project environment.

### 3.6. Git synchronization policy

The startup script follows a conservative Git synchronization policy.

| Git state | Behavior |
|---|---|
| Clean working tree on `main` | Runs `git pull --ff-only origin main` |
| Uncommitted changes | Skips automatic pull |
| Feature branch | Skips automatic pull |
| Diverged history | Stops if the fast-forward pull fails |

The script never automatically resets, stashes, rebases or force-pushes changes.

Teammates remain responsible for resolving merge conflicts and synchronizing their feature branches intentionally.

## 4. Environment variables

### 4.1. AWS session configuration

The startup script configures the following variables:

| Variable | Purpose |
|---|---|
| `AWS_PROFILE` | Named AWS credentials profile |
| `AWS_DEFAULT_REGION` | Default AWS region |
| `AWS_REGION` | Region configuration for supported SDKs and tools |
| `AWS_PAGER` | Disables interactive AWS CLI pagination |
| `CDK_DEFAULT_ACCOUNT` | Current AWS account discovered through STS |
| `CDK_DEFAULT_REGION` | CDK deployment region |
| `LAB_ROLE_ARN` | ARN of the existing Learner Lab execution role |

### 4.2. Application infrastructure configuration

When the foundation stack exists, the script retrieves:

| Variable | Purpose |
|---|---|
| `CLAIMS_BUCKET` | S3 bucket for claim documents, images, results and artifacts |
| `CLAIMS_TABLE` | DynamoDB table for claim records and processing state |

When the compute stack exists, the script additionally retrieves:

| Variable | Purpose |
|---|---|
| `DOCUMENT_CODE_KEY` | S3 object key of the deployed document Lambda package |
| `DOCUMENT_CODE_VERSION` | Exact S3 object version used by the deployment |

These values are discovered dynamically from the current account.

They must not be hardcoded in shared source code.

### 4.3. Python application configuration

The project uses Pydantic Settings for application configuration.

The `.env.example` file documents supported configuration variables.

Local `.env` files must remain excluded from Git.

Exported environment variables take precedence over corresponding values in `.env` when using the project's settings configuration.

The startup script does not rewrite `.env` or the AWS credentials file.

### 4.4. Manual AWS initialization

If the startup script is unavailable or authentication needs troubleshooting, initialize AWS manually:

```bash
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
unset AWS_SESSION_TOKEN AWS_SECURITY_TOKEN

export AWS_PROFILE=learner-lab
export AWS_DEFAULT_REGION=us-east-1
export AWS_REGION=us-east-1
export AWS_PAGER=""

aws sts get-caller-identity
aws configure list
```

Verify the selected account and region before performing deployment operations.

Do not publish credential values or unredacted account identity output.

## 5. Refreshing expired credentials

Learner Lab issues temporary credentials.

These credentials can expire during development or change when a new session starts.

Closing a browser tab or terminal does not necessarily end the lab.

Common authentication errors include:

- `ExpiredToken`
- `InvalidClientTokenId`
- `UnrecognizedClientException`
- `Unable to locate credentials`

If authentication fails:

1. Check whether Learner Lab is active.
2. Start the lab if necessary.
3. Open **AWS Details → AWS CLI → Show**.
4. Open the local credentials file:

```bash
notepad.exe "$(cygpath -w "$HOME/.aws/credentials")"
```

5. Replace all three temporary credential values under `[learner-lab]`.
6. Preserve existing profiles.
7. Save the credentials file.
8. Rerun the startup script:

```bash
source scripts/start_session.sh
```

Do not append duplicate `[learner-lab]` sections or overwrite unrelated profiles.

No Python reinstallation, new virtual environment or CDK reinitialization is required.

If `AccessDenied` persists with valid credentials, investigate Learner Lab service restrictions instead of repeatedly refreshing credentials.

## 6. Working locally and running tests

### 6.1. Tasks that require AWS

| Task | Active lab needed? |
|---|---|
| Python application development | No |
| Git operations | No |
| Ruff linting and formatting | No |
| Local unit tests | No |
| Local integration tests | No |
| Synthetic PDF generation | No |
| Local Ollama development | No |
| Local Streamlit development | No |
| Local ML training | No |
| Asset-free CDK synthesis without AWS lookups | Usually no |
| CloudFormation deployment | Yes |
| S3 integration tests | Yes |
| DynamoDB integration tests | Yes |
| Textract extraction tests | Yes |
| Lambda invocation tests | Yes |
| Step Functions execution tests | Yes |
| SageMaker deployment and inference | Yes |

CDK synthesis may still require account and deployment configuration, even when it does not make AWS API calls.

### 6.2. Local code quality checks

Run Ruff:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

Apply formatting when needed:

```bash
uv run ruff format .
```

### 6.3. Local regression tests

Run all tests that are not marked as requiring AWS:

```bash
uv run pytest -m "not aws" -q
```

Run unit tests only:

```bash
uv run pytest tests/unit -v
```

Run local integration tests:

```bash
uv run pytest tests/integration -m "not aws" -v
```

These commands are intended for local development without making billable AWS requests.

### 6.4. AWS integration tests

Initialize AWS mode before running cloud integration tests:

```bash
source scripts/start_session.sh
```

Verify the selected AWS identity:

```bash
aws sts get-caller-identity
```

To list AWS integration tests without executing them:

```bash
uv run pytest -m aws --collect-only -q
```

Run only the AWS integration tests required for the current development task.

To execute the complete AWS-marked suite intentionally:

```bash
uv run pytest -m aws -v
```

AWS integration tests may create temporary objects, submit Textract jobs, invoke Lambda functions or use other billable services.

Do not run the complete test suite indiscriminately.

### 6.5. Optional local services

Start Docker Desktop only when the current task requires containers.

Start Ollama only when working with local generative AI functionality.

Neither service is required for ordinary Python development or AWS CLI operations.

Avoid running unnecessary background services to conserve local CPU and memory resources.

## 7. Infrastructure and deployment management

### 7.1. Infrastructure as code

The project uses AWS CDK to define infrastructure and CloudFormation to deploy it.

The current infrastructure is organized into separate stacks.

| Stack | Responsibility |
|---|---|
| `InsuranceClaimsFoundation` | S3 storage and DynamoDB |
| `InsuranceClaimsCompute` | Document processing Lambda |

Additional stacks or resources will be introduced as workflow orchestration, ingestion, scoring, review and ML infrastructure are implemented.

The startup script discovers existing foundation and compute resources. It does not automatically deploy infrastructure.

### 7.2. Learner Lab IAM restrictions

Learner Lab restricts IAM operations.

The project must reuse the existing `LabRole`.

Do not:

- Create unauthorized IAM users or roles.
- Modify Academy-managed resources.
- Modify the permissions of the existing LabRole.
- Attempt to bypass Learner Lab restrictions.
- Run standard `cdk bootstrap`.

Use the project's adapted CDK synthesis and CloudFormation deployment procedure.

### 7.3. Lambda deployment artifacts

The document processing Lambda uses Python 3.13 on Linux x86_64.

Runtime dependencies are isolated from development-only dependencies.

The relevant files are:

```text
infra/requirements/document-lambda.in
infra/requirements/document-lambda.txt
scripts/package_document_lambda.py
```

Generated deployment artifacts are stored locally under:

```text
artifacts/lambda/
```

Deployment packages must contain Linux-compatible runtime dependencies.

Windows-specific compiled Python extensions must not be included in Lambda packages.

Generated ZIP archives, installed dependency directories and model weights must not be committed to Git.

### 7.4. Versioned artifact storage

Lambda deployment artifacts are uploaded to the project S3 bucket using content-addressed object keys.

Example structure:

```text
deployment/
└── lambda/
    └── document-processor/
        └── <package-sha256>.zip
```

CloudFormation references the exact S3 object key and version.

This provides reproducible deployment configuration and prevents accidental replacement of an existing deployment artifact.

The startup script recovers the deployed artifact configuration from CloudFormation and verifies that the referenced object version still exists in S3.

It does not rebuild or upload the package automatically.

### 7.5. Deployment separation

Environment initialization and infrastructure deployment are separate operations.

Starting a development session must not automatically:

- Rebuild Lambda packages.
- Upload deployment artifacts.
- Create CloudFormation change sets.
- Execute deployments.
- Create SageMaker endpoints.
- Delete existing infrastructure.

Deployment operations must be intentional, reviewed and verified.

## 8. Learner Lab service restrictions and project rules

The project uses services and operations permitted by AWS Academy Learner Lab.

The selected development region is `us-east-1`.

The permitted Learner Lab regions are `us-east-1` and `us-west-2`.

### 8.1. Service compatibility

The project has verified access to several required AWS services through read-only checks and selected real integration tests.

Successful read-only checks do not guarantee permission to create resources or invoke every service operation.

Bedrock and Bedrock Guardrails listing requests were denied in the audited account.

The agreed alternatives are:

- Python/Pydantic normalization and validation.
- Deterministic claim summaries.
- Optional local Ollama functionality.
- A custom human review interface instead of relying on unavailable managed review functionality.

SageMaker listing operations succeeded, but creation, training, deployment and inference permissions must be verified for the specific operations being used.

Use only permitted instance types and monitor costs.

### 8.2. Independent development accounts

Each teammate develops using their own Learner Lab account.

The final integrated demonstration uses one designated account.

Share:

- Application source code.
- Infrastructure definitions.
- Dependency lockfiles.
- Shared data contracts.
- Test fixtures.
- Approved model artifacts.
- Reproducible deployment procedures.

Do not share:

- AWS access keys.
- AWS secret keys.
- AWS session tokens.
- Personal credential files.
- Unauthorized cross-account access.

All collaboration and resource usage must comply with course and Learner Lab rules.

## 9. End-of-work checklist

Before ending a development session:

- [ ] Save all source files.
- [ ] Run relevant local tests.
- [ ] Run Ruff checks.
- [ ] Review Git status.
- [ ] Commit completed and verified changes.
- [ ] Push safe changes to GitHub.
- [ ] Check for running SageMaker training jobs.
- [ ] Check for unnecessary active endpoints or compute resources.
- [ ] Preserve required model artifacts and results.
- [ ] Stop or delete unnecessary billable resources according to the cleanup procedure.
- [ ] Check remaining Learner Lab credits.
- [ ] Click **End Lab** when finished with AWS work.

Optionally clear the current shell's AWS configuration:

```bash
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
unset AWS_SESSION_TOKEN AWS_SECURITY_TOKEN
unset AWS_PROFILE AWS_DEFAULT_PROFILE
unset AWS_DEFAULT_REGION AWS_REGION AWS_PAGER
unset CDK_DEFAULT_ACCOUNT CDK_DEFAULT_REGION
unset CLAIMS_BUCKET CLAIMS_TABLE LAB_ROLE_ARN
unset DOCUMENT_CODE_KEY DOCUMENT_CODE_VERSION
```

Closing the terminal also removes variables exported only within that shell.

### Important: End Lab versus Reset Lab

Ending a lab session is not the same as resetting it.

Project resources generally persist between sessions, subject to Academy policies and resource-specific behavior.

Ending the session does not guarantee that every billable resource stops.

Do not click **Reset Lab** unless you intend to erase the environment.

Credits do not replenish merely by restarting a lab session.

## 10. Troubleshooting

| Symptom | Recommended action |
|---|---|
| `uv: command not found` | Restart Git Bash and VS Code after installation and verify PATH. |
| `aws: command not found` | Verify AWS CLI installation and PATH. |
| `cdk: command not found` | Verify AWS CDK CLI installation. |
| `Unable to locate credentials` | Check the named profile and credentials file location. |
| `ExpiredToken` | Refresh all three temporary credential values. |
| Wrong account returned by STS | Stop, clear stale credentials and verify the selected profile. |
| `AccessDenied` | Verify identity, region and Learner Lab permissions. |
| Missing foundation stack warning | Deploy the foundation stack when required. |
| Missing compute stack warning | Deploy the compute stack when required. |
| Missing S3 artifact | Investigate the referenced deployment artifact before redeploying. |
| CDK listing skipped | The current application has incomplete compute configuration. |
| Git pull skipped | Review uncommitted changes or the current feature branch. |
| Git fast-forward pull failed | Resolve diverged history intentionally. |
| Dependency lockfile mismatch | Review dependency changes and update the lockfile intentionally. |
| OneDrive hardlink error | Use `UV_LINK_MODE=copy`. |
| Ruff check failed | Correct the reported code quality issues. |
| Docker daemon unavailable | Start Docker Desktop only if needed. |
| Ollama unavailable | Start the local Ollama service only if needed. |
| Environment variables missing after startup | Execute the script using `source`, not `bash`. |

### 10.1. Verify the current development environment

```bash
git status --short
git branch --show-current

python --version
uv --version

which python
```

### 10.2. Verify the current AWS configuration

```bash
aws sts get-caller-identity
aws configure list
```

### 10.3. Verify deployed project resources

```bash
echo "$CLAIMS_BUCKET"
echo "$CLAIMS_TABLE"
echo "$DOCUMENT_CODE_KEY"
echo "$DOCUMENT_CODE_VERSION"
```

These variables may be empty when the corresponding infrastructure has not yet been deployed.

### 10.4. Verify the startup script syntax

```bash
bash -n scripts/start_session.sh
```

No output indicates that the Bash syntax check passed.

A successful syntax check does not guarantee successful AWS authentication or resource discovery.

## 11. Security and data protection

Never commit:

- AWS access keys.
- AWS secret access keys.
- AWS session tokens.
- Local AWS credentials files.
- `.env` files containing secrets.
- Private keys.
- Sensitive account configuration.
- Unauthorized or confidential insurance claim data.

Never paste AWS credentials into chat applications or send them to a teammate.

Use synthetic claim data for development, integration testing and demonstrations.

Preserve S3 public access restrictions, encryption and versioning.

Use the existing authorized Learner Lab role and follow the principle of limiting unnecessary resource access and operations.

## 12. Daily quick reference

### Start an AWS development session

Start Learner Lab, refresh credentials if necessary, then run:

```bash
source scripts/start_session.sh
```

### Start a local development session

```bash
source scripts/start_session.sh --offline
```

### Run local tests

```bash
uv run pytest -m "not aws" -q
```

### Run code quality checks

```bash
uv run ruff check .
```

### Review changes

```bash
git status --short
git diff
```

### End a development session

Save, test, commit and push completed work.

Check billable AWS resources and remaining credits.

Click **End Lab**, not **Reset Lab**.