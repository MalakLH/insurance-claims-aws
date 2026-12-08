
#!/usr/bin/env bash

# Insurance Claims Automation
# Development session initialization
#
# Usage:
#   source scripts/start_session.sh
#   source scripts/start_session.sh --aws
#   source scripts/start_session.sh --offline
#
# This script does not deploy or delete AWS resources.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "This script must be sourced."
    echo "Usage: source scripts/start_session.sh [--aws|--offline]"
    exit 1
fi


session_info() {
    printf '\033[1;34m[INFO]\033[0m %s\n' "$1"
}


session_success() {
    printf '\033[1;32m[OK]\033[0m %s\n' "$1"
}


session_warning() {
    printf '\033[1;33m[WARNING]\033[0m %s\n' "$1"
}


session_error() {
    printf '\033[1;31m[ERROR]\033[0m %s\n' "$1" >&2
}


clear_aws_session() {
    unset AWS_ACCESS_KEY_ID
    unset AWS_SECRET_ACCESS_KEY
    unset AWS_SESSION_TOKEN
    unset AWS_SECURITY_TOKEN

    unset AWS_PROFILE
    unset AWS_DEFAULT_PROFILE
    unset AWS_DEFAULT_REGION
    unset AWS_REGION
    unset AWS_PAGER

    unset CDK_DEFAULT_ACCOUNT
    unset CDK_DEFAULT_REGION

    unset CLAIMS_STATE_MACHINE_ARN

    unset CLAIMS_BUCKET
    unset CLAIMS_TABLE
    unset LAB_ROLE_ARN
    unset DOCUMENT_CODE_KEY
    unset DOCUMENT_CODE_VERSION

    unset INGESTION_CODE_KEY
    unset INGESTION_CODE_VERSION
    unset INGESTION_PACKAGE_HASH
}


start_session() {
    local mode="${1:---aws}"
    local project_root
    local current_branch
    local git_changes
    local tool
    local stack_names
    local template
    local artifact_config
    local artifact_bucket
    local artifact_key
    local artifact_version
    local value

    local required_tools=(git uv)

    # --------------------------------------------------
    # 1. Validate execution mode
    # --------------------------------------------------

    if [[ "$#" -gt 1 ]] || \
       [[ "$mode" != "--aws" && "$mode" != "--offline" ]]; then
        session_error "Invalid arguments."
        echo "Usage: source scripts/start_session.sh [--aws|--offline]"
        return 1
    fi

    if [[ "$mode" == "--aws" ]]; then
        required_tools+=(aws node cdk)
    fi

    clear_aws_session

    project_root="$(
        cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd
    )" || return 1

    cd "$project_root" || return 1

    echo
    echo "=================================================="
    echo " Insurance Claims AWS - Development Session"
    echo "=================================================="
    echo

    session_info "Selected mode: $mode"

    # --------------------------------------------------
    # 2. Check development tools
    # --------------------------------------------------

    session_info "Checking required development tools..."

    for tool in "${required_tools[@]}"; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            session_error "Missing required tool: $tool"
            return 1
        fi
    done

    session_success "Required development tools available"

    # --------------------------------------------------
    # 3. Synchronize Git repository
    # --------------------------------------------------

    session_info "Checking Git repository..."

    current_branch=$(git branch --show-current) || return 1
    git_changes=$(git status --porcelain) || return 1

    if [[ -n "$git_changes" ]]; then
        session_warning "Uncommitted changes detected."
        session_info "Skipping automatic Git pull."

    elif [[ "$current_branch" == "main" ]]; then
        git pull --ff-only origin main || return 1
        session_success "Repository synchronized"

    else
        session_info "Current branch: $current_branch"
        session_info "Skipping automatic pull on non-main branch."
    fi

    # --------------------------------------------------
    # 4. Synchronize Python dependencies
    # --------------------------------------------------

    session_info "Synchronizing Python dependencies..."

    # Avoid Windows/OneDrive hardlink compatibility issues.
    export UV_LINK_MODE=copy

    # Avoid using a virtual environment from another project.
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        if declare -F deactivate >/dev/null 2>&1; then
            deactivate
        else
            unset VIRTUAL_ENV
        fi
    fi

    uv sync --locked --group infra || return 1

    # Support Windows Git Bash and Linux/macOS.
    if [[ -f ".venv/Scripts/activate" ]]; then
        source .venv/Scripts/activate || return 1

    elif [[ -f ".venv/bin/activate" ]]; then
        source .venv/bin/activate || return 1

    else
        session_error "Virtual environment activation file not found."
        return 1
    fi

    session_success "Python environment ready"

    # --------------------------------------------------
    # 5. Offline mode
    # --------------------------------------------------

    if [[ "$mode" == "--offline" ]]; then
        session_info "Skipping AWS initialization."

        uv run ruff check . || return 1

        echo
        echo "=================================================="
        echo " Offline development session ready"
        echo "=================================================="
        echo

        printf "Project: %s\n" "$project_root"
        printf "Branch:  %s\n" "$current_branch"
        printf "Python:  %s\n" "$(python --version)"
        printf "Mode:    Offline\n"

        echo

        session_success "You are ready for local development."

        echo "Run local tests with:"
        echo '  uv run pytest -m "not aws" -q'

        return 0
    fi

    # --------------------------------------------------
    # 6. Configure AWS
    # --------------------------------------------------

    export AWS_PROFILE=learner-lab
    export AWS_DEFAULT_REGION=us-east-1
    export AWS_REGION=us-east-1
    export AWS_PAGER=""

    session_info "Validating AWS credentials..."

    if ! CDK_DEFAULT_ACCOUNT=$(
        aws sts get-caller-identity \
            --query Account \
            --output text
    ); then
        session_error "AWS authentication failed."

        echo
        echo "Make sure that:"
        echo "  1. AWS Learner Lab is running."
        echo "  2. The learner-lab profile exists."
        echo "  3. Temporary credentials are valid."
        echo
        echo "Refresh credentials if necessary, then rerun:"
        echo "  source scripts/start_session.sh"

        return 1
    fi

    if [[ ! "$CDK_DEFAULT_ACCOUNT" =~ ^[0-9]{12}$ ]]; then
        session_error "Invalid AWS account ID."
        return 1
    fi

    export CDK_DEFAULT_ACCOUNT
    export CDK_DEFAULT_REGION="$AWS_DEFAULT_REGION"

    session_success "AWS authentication successful"

    # --------------------------------------------------
    # 7. Retrieve existing LabRole
    # --------------------------------------------------

    session_info "Retrieving existing LabRole..."

    LAB_ROLE_ARN=$(
        aws iam get-role \
            --role-name LabRole \
            --query Role.Arn \
            --output text
    ) || return 1

    if [[ -z "$LAB_ROLE_ARN" || "$LAB_ROLE_ARN" == "None" ]]; then
        session_error "LabRole could not be retrieved."
        return 1
    fi

    export LAB_ROLE_ARN

    session_success "Existing LabRole retrieved"

    # --------------------------------------------------
    # 8. Discover deployed infrastructure
    # --------------------------------------------------

    session_info "Discovering deployed CloudFormation stacks..."

    stack_names=$(
        aws cloudformation list-stacks \
            --stack-status-filter \
                CREATE_COMPLETE \
                UPDATE_COMPLETE \
                UPDATE_ROLLBACK_COMPLETE \
                IMPORT_COMPLETE \
                IMPORT_ROLLBACK_COMPLETE \
            --query "StackSummaries[].StackName" \
            --output text
    ) || return 1

    # --------------------------------------------------
    # 9. Retrieve foundation resources
    # --------------------------------------------------

    if printf '%s\n' "$stack_names" |
        tr '\t' '\n' |
        grep -Fxq "InsuranceClaimsFoundation"; then

        session_info "Retrieving foundation resources..."

        CLAIMS_BUCKET=$(
            aws cloudformation describe-stacks \
                --stack-name InsuranceClaimsFoundation \
                --query "Stacks[0].Outputs[?OutputKey=='ClaimsBucketName'].OutputValue | [0]" \
                --output text
        ) || return 1

        CLAIMS_TABLE=$(
            aws cloudformation describe-stacks \
                --stack-name InsuranceClaimsFoundation \
                --query "Stacks[0].Outputs[?OutputKey=='ClaimsTableName'].OutputValue | [0]" \
                --output text
        ) || return 1

        for value in "$CLAIMS_BUCKET" "$CLAIMS_TABLE"; do
            if [[ -z "$value" || "$value" == "None" || "$value" == "null" ]]; then
                session_error "Missing foundation resource configuration."
                return 1
            fi
        done

        export CLAIMS_BUCKET
        export CLAIMS_TABLE

        session_success "Foundation resources retrieved"

    else
        session_warning "No completed foundation stack found."
        session_info "Skipping foundation resource discovery."
    fi

    # --------------------------------------------------
    # 10. Recover deployed Lambda artifact
    # --------------------------------------------------

    if printf '%s\n' "$stack_names" |
        tr '\t' '\n' |
        grep -Fxq "InsuranceClaimsCompute"; then

        if [[ -z "${CLAIMS_BUCKET:-}" ]]; then
            session_error "Compute stack exists but foundation configuration is missing."
            return 1
        fi

        session_info "Recovering deployed Lambda configuration..."

        template=$(
            aws cloudformation get-template \
                --stack-name InsuranceClaimsCompute \
                --template-stage Original \
                --query TemplateBody \
                --output json
        ) || return 1

        artifact_config=$(
            printf '%s' "$template" | uv run python -c '
import json
import sys

template = json.load(sys.stdin)

if isinstance(template, str):
    template = json.loads(template)

for resource in template["Resources"].values():
    if resource["Type"] != "AWS::Lambda::Function":
        continue

    properties = resource["Properties"]

    if properties.get("FunctionName") != "insurance-claims-document-processor":
        continue

    code = properties["Code"]

    values = [
        code["S3Bucket"],
        code["S3Key"],
        code["S3ObjectVersion"],
    ]

    if not all(isinstance(value, str) and value for value in values):
        raise RuntimeError("Expected literal S3 deployment configuration")

    print(*values, sep="\t")
    break
else:
    raise RuntimeError("Document processor Lambda not found")
'
        ) || return 1

        IFS=$'\t' read -r \
            artifact_bucket \
            artifact_key \
            artifact_version <<< "$artifact_config"

        if [[ "$artifact_bucket" != "$CLAIMS_BUCKET" ]]; then
            session_error "Deployment artifact bucket mismatch."
            return 1
        fi

        if [[ -z "$artifact_key" || -z "$artifact_version" ]]; then
            session_error "Incomplete Lambda artifact configuration."
            return 1
        fi

        session_info "Verifying versioned deployment artifact in S3..."

        aws s3api head-object \
            --bucket "$artifact_bucket" \
            --key "$artifact_key" \
            --version-id "$artifact_version" \
            >/dev/null || return 1

        export DOCUMENT_CODE_KEY="$artifact_key"
        export DOCUMENT_CODE_VERSION="$artifact_version"

        session_success "Deployed Lambda artifact verified"

    else
        session_warning "No completed compute stack found."
        session_info "Skipping Lambda artifact discovery."
    fi

        # --------------------------------------------------
    # Discover deployed orchestration resources
    # --------------------------------------------------

    if printf '%s\n' "$stack_names" |
        tr '\t' '\n' |
        grep -Fxq "InsuranceClaimsOrchestration"; then

        session_info "Retrieving orchestration resources..."

        CLAIMS_STATE_MACHINE_ARN=$(
            aws cloudformation describe-stacks \
                --stack-name InsuranceClaimsOrchestration \
                --query "Stacks[0].Outputs[?OutputKey=='DocumentStateMachineArn'].OutputValue | [0]" \
                --output text
        ) || return 1

        if [[ -z "$CLAIMS_STATE_MACHINE_ARN" || \
              "$CLAIMS_STATE_MACHINE_ARN" == "None" || \
              "$CLAIMS_STATE_MACHINE_ARN" == "null" ]]; then
            session_error "State machine ARN could not be retrieved."
            return 1
        fi

        export CLAIMS_STATE_MACHINE_ARN

        value=$(
            aws stepfunctions describe-state-machine \
                --state-machine-arn "$CLAIMS_STATE_MACHINE_ARN" \
                --query status \
                --output text
        ) || return 1

        if [[ "$value" != "ACTIVE" ]]; then
            session_error "State machine is not active: $value"
            return 1
        fi

        session_success "Orchestration resources verified"

    else
        session_warning "No completed orchestration stack found."
        session_info "Skipping state machine discovery."
    fi


    # --------------------------------------------------
    # Recover deployed ingestion Lambda artifact
    # --------------------------------------------------

    if printf '%s\n' "$stack_names" |
        tr '\t' '\n' |
        grep -Fxq "InsuranceClaimsIngestion"; then

        session_info "Recovering ingestion Lambda configuration..."

        template=$(
            aws cloudformation get-template \
                --stack-name InsuranceClaimsIngestion \
                --template-stage Original \
                --query TemplateBody \
                --output json
        ) || return 1

        artifact_config=$(
            printf '%s' "$template" | uv run python -c '
import json
import sys

template = json.load(sys.stdin)

if isinstance(template, str):
    template = json.loads(template)

for resource in template["Resources"].values():
    if resource["Type"] != "AWS::Lambda::Function":
        continue

    properties = resource["Properties"]

    if properties.get("FunctionName") != "insurance-claims-ingestion":
        continue

    code = properties["Code"]

    values = [
        code["S3Bucket"],
        code["S3Key"],
        code["S3ObjectVersion"],
    ]

    if not all(isinstance(value, str) and value for value in values):
        raise RuntimeError("Invalid ingestion artifact configuration")

    print(*values, sep="\t")
    break
else:
    raise RuntimeError("Ingestion Lambda not found")
'
        ) || return 1

        IFS=$'\t' read -r \
            artifact_bucket \
            artifact_key \
            artifact_version <<< "$artifact_config"

        if [[ "$artifact_bucket" != "$CLAIMS_BUCKET" ]]; then
            session_error "Ingestion artifact bucket mismatch."
            return 1
        fi

        if [[ -z "$artifact_key" || -z "$artifact_version" ]]; then
            session_error "Incomplete ingestion artifact configuration."
            return 1
        fi

        aws s3api head-object \
            --bucket "$artifact_bucket" \
            --key "$artifact_key" \
            --version-id "$artifact_version" \
            >/dev/null || return 1

        export INGESTION_CODE_KEY="$artifact_key"
        export INGESTION_CODE_VERSION="$artifact_version"

        session_success "Ingestion Lambda artifact verified"

    else
        session_warning "No completed ingestion stack found."
    fi


    # --------------------------------------------------
    # 11. Run development checks
    # --------------------------------------------------

    session_info "Running Ruff checks..."

    uv run ruff check . || return 1

    session_success "Ruff checks passed"

    # The current CDK application requires either all four
    # compute variables or none. Skip CDK listing when only
    # the foundation stack has been deployed.

    session_info "Checking CDK stacks..."

    cdk list || return 1

    session_success "CDK checks passed"

    # --------------------------------------------------
    # 12. Display session summary
    # --------------------------------------------------

    echo
    echo "=================================================="
    echo " AWS development session ready"
    echo "=================================================="
    echo

    printf "Project:          %s\n" "$project_root"
    printf "Branch:           %s\n" "$current_branch"
    printf "Python:           %s\n" "$(python --version)"
    printf "AWS profile:      %s\n" "$AWS_PROFILE"
    printf "AWS region:       %s\n" "$AWS_DEFAULT_REGION"
    printf "Claims bucket:    %s\n" "${CLAIMS_BUCKET:-Not deployed}"
    printf "Claims table:     %s\n" "${CLAIMS_TABLE:-Not deployed}"
    printf "State machine:    %s\n" "${CLAIMS_STATE_MACHINE_ARN:-Not deployed}"
    printf "Artifact key:     %s\n" "${DOCUMENT_CODE_KEY:-Not deployed}"
    printf "Artifact version: %s\n" "${DOCUMENT_CODE_VERSION:-Not deployed}"

    echo

    session_success "You are ready to start developing."

    echo
    echo "Local tests:"
    echo '  uv run pytest -m "not aws" -q'
    echo
    echo "AWS integration tests:"
    echo '  uv run pytest -m aws -v'
    echo
    echo "Run only the AWS tests needed for your current task."
    echo "No cloud resources were created or modified."
    echo

    return 0
}


# Execute initialization and propagate its return status
# without closing the user's terminal.
start_session "$@"
