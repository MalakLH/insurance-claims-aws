import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from botocore.exceptions import ClientError

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.ingestion.events import parse_manifest_event
from src.ingestion.manifest import load_manifest
from src.ingestion.repository import (
    ClaimRepository,
    ClaimStateError,
)

MAX_RECOVERY_AGE = timedelta(days=89)


@dataclass(frozen=True)
class IngestionResult:
    claim_id: str
    status: str
    execution_arn: str
    registration_created: bool
    execution_reused: bool



def build_workflow_input(
    manifest: ClaimManifest,
    manifest_reference: S3ObjectReference,
) -> str:
    """Build deterministic input for the complete claims workflow."""

    payload = {
        "claim_id": manifest.claim_id,
        "manifest_reference": manifest_reference.model_dump(
            mode="json"
        ),
    }

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def build_execution_arn(
    state_machine_arn: str,
    execution_name: str,
) -> str:
    """Derive an execution ARN from an unqualified state machine ARN."""

    parts = state_machine_arn.split(":")

    if (
        len(parts) != 7
        or parts[2] != "states"
        or parts[5] != "stateMachine"
        or not parts[6]
    ):
        raise ValueError("Invalid state machine ARN")

    parts[5] = "execution"

    return f"{':'.join(parts)}:{execution_name}"


class IngestionService:
    """Coordinate claim registration and workflow execution."""

    def __init__(
        self,
        repository: ClaimRepository | None = None,
        state_machine_arn: str | None = None,
    ) -> None:

        self.settings = get_settings()

        self.state_machine_arn = (
            state_machine_arn
            if state_machine_arn is not None
            else self.settings.claims_state_machine_arn
        )

        if not self.state_machine_arn.strip():
            raise ValueError("Claims state machine is not configured")

        self.repository = repository if repository is not None else ClaimRepository()

        self.stepfunctions = get_aws_client("stepfunctions")

    def start_or_recover_execution(
        self,
        execution_name: str,
        workflow_input: str,
    ) -> tuple[str, bool]:
        """Start a workflow or recover an existing execution."""

        expected_arn = build_execution_arn(
            self.state_machine_arn,
            execution_name,
        )

        try:
            response = self.stepfunctions.start_execution(
                stateMachineArn=self.state_machine_arn,
                name=execution_name,
                input=workflow_input,
            )

            return response["executionArn"], False

        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ExecutionAlreadyExists":
                raise

        existing = self.stepfunctions.describe_execution(
            executionArn=expected_arn,
        )

        if existing["stateMachineArn"] != self.state_machine_arn:
            raise ClaimStateError("Existing execution belongs to another workflow")

        if existing["input"] != workflow_input:
            raise ClaimStateError("Existing execution has different input")

        return existing["executionArn"], True

    def process_event(
        self,
        event: dict[str, Any],
    ) -> IngestionResult:
        """Process a manifest upload event."""

        upload_event = parse_manifest_event(
            event,
            expected_bucket=self.settings.claims_bucket,
        )

        manifest = load_manifest(upload_event)

        registration = self.repository.register_claim(
            manifest,
            upload_event.manifest_reference,
        )

        item = registration.item

        existing_execution = item.get("execution_arn")

        if existing_execution:
            return IngestionResult(
                claim_id=manifest.claim_id,
                status=item["status"],
                execution_arn=existing_execution,
                registration_created=registration.created,
                execution_reused=True,
            )

        if item["status"] != ClaimStatus.SUBMITTED.value:
            raise ClaimStateError("Claim is not in a valid submission state")

        created_at = datetime.fromisoformat(item["created_at"])

        if datetime.now(UTC) - created_at >= MAX_RECOVERY_AGE:
            raise ClaimStateError("Submission is too old for automatic recovery")

        workflow_input = build_workflow_input(
    manifest,
    upload_event.manifest_reference,
)

        execution_arn, execution_reused = self.start_or_recover_execution(
            execution_name=item["execution_name"],
            workflow_input=workflow_input,
        )

        
        updated = self.repository.get_claim(
            manifest.claim_id
        )

        if updated is None:
            raise ClaimStateError(
                "Registered claim could not be retrieved"
            )

        return IngestionResult(
            claim_id=manifest.claim_id,
            status=updated["status"],
            execution_arn=execution_arn,
            registration_created=registration.created,
            execution_reused=execution_reused,
        )

