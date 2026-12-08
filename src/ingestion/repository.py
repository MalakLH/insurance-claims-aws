from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from botocore.exceptions import ClientError

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.decision import ClaimDecision
from src.contracts.enums import ClaimStatus, RoutingDecision
from src.contracts.feedback import ReviewFeedback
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


def serialize_result_reference(
    reference: S3ObjectReference,
    claim_id: str,
) -> dict[str, Any]:
    if not reference.version_id or reference.version_id == "null":
        raise ValueError("Result reference must have a version ID")

    if reference.bucket != get_settings().claims_bucket:
        raise ValueError("Result reference belongs to an unexpected bucket")

    if not reference.key.startswith(f"claims/{claim_id}/"):
        raise ValueError("Result reference belongs to a different claim")

    return reference.model_dump(
        mode="json",
        exclude_none=True,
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

    def _transition(
        self,
        claim_id: str,
        expected_status: ClaimStatus,
        target_status: ClaimStatus,
        attributes: dict[str, Any],
        execution_arn: str | None = None,
    ) -> dict[str, Any]:
        timestamp = utc_now()

        names = {
            "#status": "status",
        }

        values = {
            ":expected": expected_status.value,
            ":target": target_status.value,
            ":updated_at": timestamp,
        }

        assignments = [
            "#status = :target",
            "updated_at = :updated_at",
        ]

        for index, (key, value) in enumerate(attributes.items()):
            name_alias = f"#attr{index}"
            value_alias = f":value{index}"

            names[name_alias] = key
            values[value_alias] = value

            assignments.append(f"{name_alias} = {value_alias}")

        condition = "attribute_exists(claim_id) AND #status = :expected"

        if execution_arn is not None:
            if not execution_arn.strip():
                raise ValueError("Execution ARN is required")

            condition += " AND execution_arn = :execution_arn"
            values[":execution_arn"] = execution_arn

        try:
            response = self.table.update_item(
                Key={"claim_id": claim_id},
                UpdateExpression="SET " + ", ".join(assignments),
                ConditionExpression=condition,
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
                ReturnValues="ALL_NEW",
            )

            return response["Attributes"]

        except ClientError as exc:
            if not is_conditional_failure(exc):
                raise

            existing = self.get_claim(claim_id)

            if existing is None:
                raise ClaimStateError(f"Claim {claim_id} is not registered") from exc

            if (
                execution_arn is not None
                and existing.get("execution_arn") != execution_arn
            ):
                raise ClaimStateError(
                    f"Execution conflict for claim {claim_id}"
                ) from exc

            same_operation = all(
                existing.get(key) == value for key, value in attributes.items()
            )

            already_completed = existing["status"] == target_status.value or (
                target_status == ClaimStatus.PENDING_REVIEW
                and existing["status"] == ClaimStatus.REVIEWED.value
            )

            if already_completed and same_operation:
                return existing

            raise ClaimStateError(
                f"Cannot transition claim {claim_id} "
                f"from {existing['status']} "
                f"to {target_status.value}"
            ) from exc


    def complete_processing(
        self,
        decision: ClaimDecision,
        execution_arn: str,
        decision_reference: S3ObjectReference,
        document_reference: S3ObjectReference | None = None,
        vision_reference: S3ObjectReference | None = None,
        scoring_reference: S3ObjectReference | None = None,
        summary_reference: S3ObjectReference | None = None,
    ) -> dict[str, Any]:
        claim_id = decision.claim_id

        if decision.decision == RoutingDecision.FAST_TRACK:
            if any(
                reference is None
                for reference in (
                    document_reference,
                    vision_reference,
                    scoring_reference,
                )
            ):
                raise ValueError(
                    "Fast-track requires all processing results"
                )

            target_status = ClaimStatus.FAST_TRACKED

        else:
            target_status = ClaimStatus.PENDING_REVIEW

        attributes = {
            "decision": decision.decision.value,
            "decision_reasons": [
                reason.value for reason in decision.reasons
            ],
            "decision_reference": serialize_result_reference(
                decision_reference,
                claim_id,
            ),
            "policy_version": decision.policy_version,
            "processing_completed_at": (
                decision.decided_at.isoformat()
            ),
        }

        references = {
            "document_result_reference": document_reference,
            "vision_result_reference": vision_reference,
            "scoring_result_reference": scoring_reference,
            "summary_reference": summary_reference,
        }

        for name, reference in references.items():
            if reference is not None:
                attributes[name] = serialize_result_reference(
                    reference,
                    claim_id,
                )

        return self._transition(
            claim_id=claim_id,
            expected_status=ClaimStatus.PROCESSING,
            target_status=target_status,
            attributes=attributes,
            execution_arn=execution_arn,
        )

    def complete_review(
        self,
        feedback: ReviewFeedback,
        feedback_reference: S3ObjectReference,
    ) -> dict[str, Any]:
        attributes = {
            "feedback_id": feedback.feedback_id,
            "reviewer_id": feedback.reviewer_id,
            "review_outcome": feedback.outcome.value,
            "feedback_reference": serialize_result_reference(
                feedback_reference,
                feedback.claim_id,
            ),
            "reviewed_at": feedback.reviewed_at.isoformat(),
        }

        return self._transition(
            claim_id=feedback.claim_id,
            expected_status=ClaimStatus.PENDING_REVIEW,
            target_status=ClaimStatus.REVIEWED,
            attributes=attributes,
        )

    def mark_failed(
        self,
        claim_id: str,
        execution_arn: str,
        error_code: str,
        error_message: str,
    ) -> dict[str, Any]:
        if not error_code.strip():
            raise ValueError("Error code is required")

        if not error_message.strip():
            raise ValueError("Error message is required")

        return self._transition(
            claim_id=claim_id,
            expected_status=ClaimStatus.PROCESSING,
            target_status=ClaimStatus.FAILED,
            attributes={
                "error_code": error_code,
                "error_message": error_message[:2000],
            },
            execution_arn=execution_arn,
        )
