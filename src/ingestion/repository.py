from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from botocore.exceptions import ClientError

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus
from src.core.aws import AWS_CLIENT_CONFIG, get_aws_session
from src.core.config import get_settings


class ClaimConflictError(RuntimeError):
    """Claim ID already belongs to a different submission."""


class ClaimStateError(RuntimeError):
    """Invalid claim state transition."""


@dataclass(frozen=True)
class RegistrationResult:
    created: bool
    item: dict[str, Any]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def is_conditional_failure(error: ClientError) -> bool:
    return error.response["Error"]["Code"] == "ConditionalCheckFailedException"


def matches_manifest(
    item: dict[str, Any],
    reference: S3ObjectReference,
) -> bool:
    return (
        item.get("manifest_bucket") == reference.bucket
        and item.get("manifest_key") == reference.key
        and item.get("manifest_version_id") == reference.version_id
    )


class ClaimRepository:
    """Manage claim persistence in DynamoDB."""

    def __init__(self, table_name: str | None = None) -> None:
        self.table_name = (
            table_name if table_name is not None else get_settings().claims_table
        )

        if not self.table_name.strip():
            raise ValueError("Claims table is not configured")

        dynamodb = get_aws_session().resource(
            "dynamodb",
            config=AWS_CLIENT_CONFIG,
        )

        self.table = dynamodb.Table(self.table_name)

    def get_claim(
        self,
        claim_id: str,
    ) -> dict[str, Any] | None:
        response = self.table.get_item(
            Key={"claim_id": claim_id},
            ConsistentRead=True,
        )

        return response.get("Item")

    def register_claim(
        self,
        manifest: ClaimManifest,
        manifest_reference: S3ObjectReference,
    ) -> RegistrationResult:

        if not manifest_reference.version_id or manifest_reference.version_id == "null":
            raise ValueError("Manifest version is required")

        timestamp = utc_now()

        item = {
            "claim_id": manifest.claim_id,
            "claimant_id": manifest.claimant_id,
            "status": ClaimStatus.SUBMITTED.value,
            "schema_version": manifest.schema_version,
            "manifest_bucket": manifest_reference.bucket,
            "manifest_key": manifest_reference.key,
            "manifest_version_id": manifest_reference.version_id,
            "execution_name": f"claim-{manifest.claim_id}",
            "submitted_at": manifest.submitted_at.isoformat(),
            "created_at": timestamp,
            "updated_at": timestamp,
        }

        try:
            self.table.put_item(
                Item=item,
                ConditionExpression="attribute_not_exists(claim_id)",
            )

        except ClientError as exc:
            if not is_conditional_failure(exc):
                raise

            existing = self.get_claim(manifest.claim_id)

            if existing is None:
                raise ClaimStateError(
                    "Claim disappeared after conditional write"
                ) from exc

            if not matches_manifest(existing, manifest_reference):
                raise ClaimConflictError(
                    f"Claim {manifest.claim_id} already exists "
                    "with a different manifest"
                ) from exc

            return RegistrationResult(
                created=False,
                item=existing,
            )

        return RegistrationResult(
            created=True,
            item=item,
        )

    def mark_processing(
        self,
        claim_id: str,
        manifest_reference: S3ObjectReference,
        execution_arn: str,
    ) -> dict[str, Any]:

        if not execution_arn.strip():
            raise ValueError("Execution ARN is required")

        if not manifest_reference.version_id or manifest_reference.version_id == "null":
            raise ValueError("Manifest version is required")

        try:
            response = self.table.update_item(
                Key={"claim_id": claim_id},
                UpdateExpression=(
                    "SET #status = :processing, "
                    "execution_arn = :execution_arn, "
                    "updated_at = :updated_at"
                ),
                ConditionExpression=(
                    "attribute_exists(claim_id) "
                    "AND manifest_bucket = :bucket "
                    "AND manifest_key = :key "
                    "AND manifest_version_id = :version "
                    "AND #status = :submitted "
                    "AND attribute_not_exists(execution_arn)"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                },
                ExpressionAttributeValues={
                    ":processing": ClaimStatus.PROCESSING.value,
                    ":submitted": ClaimStatus.SUBMITTED.value,
                    ":execution_arn": execution_arn,
                    ":updated_at": utc_now(),
                    ":bucket": manifest_reference.bucket,
                    ":key": manifest_reference.key,
                    ":version": manifest_reference.version_id,
                },
                ReturnValues="ALL_NEW",
            )

            return response["Attributes"]

        except ClientError as exc:
            if not is_conditional_failure(exc):
                raise

            existing = self.get_claim(claim_id)

            if existing is None:
                raise ClaimStateError(f"Claim {claim_id} is not registered") from exc

            if not matches_manifest(existing, manifest_reference):
                raise ClaimConflictError(
                    f"Manifest conflict for claim {claim_id}"
                ) from exc

            if existing.get("execution_arn") == execution_arn:
                return existing

            raise ClaimStateError(
                f"Cannot mark claim {claim_id} as processing from its current state"
            ) from exc
