import hashlib
import json
from typing import Any

from botocore.exceptions import ClientError

from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus
from src.contracts.feedback import ReviewFeedback
from src.core.storage import S3Storage
from src.ingestion.repository import (
    ClaimRepository,
    ClaimStateError,
)


def build_feedback_key(feedback: ReviewFeedback) -> str:
    """Generate a deterministic and safe feedback object key."""

    identifier = hashlib.sha256(feedback.feedback_id.encode("utf-8")).hexdigest()

    return f"claims/{feedback.claim_id}/feedback/{identifier}.json"


class ReviewService:
    """Coordinate human review persistence in S3 and DynamoDB."""

    def __init__(
        self,
        repository: ClaimRepository | None = None,
        storage: S3Storage | None = None,
    ) -> None:
        self.repository = repository if repository is not None else ClaimRepository()

        self.storage = storage if storage is not None else S3Storage()

    def _store_feedback(
        self,
        feedback: ReviewFeedback,
    ) -> S3ObjectReference:
        key = build_feedback_key(feedback)

        payload = feedback.model_dump(mode="json")

        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8")

        try:
            response = self.storage.client.put_object(
                Bucket=self.storage.bucket,
                Key=key,
                Body=body,
                ContentType="application/json",
                IfNoneMatch="*",
            )

            version_id = response.get("VersionId")

        except ClientError as exc:
            code = exc.response["Error"]["Code"]

            if code not in {"412", "PreconditionFailed"}:
                raise

            # Feedback already exists. Recover the original version
            # instead of creating another version on retry.
            response = self.storage.client.get_object(
                Bucket=self.storage.bucket,
                Key=key,
            )

            stream = response["Body"]

            try:
                existing = json.loads(stream.read())
            finally:
                stream.close()

            if existing != payload:
                raise ClaimStateError(
                    "Feedback ID already belongs to different content"
                ) from exc

            version_id = response.get("VersionId")

        if not version_id or version_id == "null":
            raise ClaimStateError("Feedback must be stored in a versioned bucket")

        return S3ObjectReference(
            bucket=self.storage.bucket,
            key=key,
            version_id=version_id,
        )

    def submit_review(
        self,
        feedback: ReviewFeedback,
    ) -> dict[str, Any]:
        claim = self.repository.get_claim(feedback.claim_id)

        if claim is None:
            raise ClaimStateError(f"Claim {feedback.claim_id} is not registered")

        # Handle retries after a successful review.
        if claim["status"] == ClaimStatus.REVIEWED.value:
            if claim.get("feedback_id") != feedback.feedback_id:
                raise ClaimStateError("Claim has already been reviewed")

            reference = S3ObjectReference.model_validate(claim["feedback_reference"])

            existing = self.storage.download_json(reference)

            if existing != feedback.model_dump(mode="json"):
                raise ClaimStateError("Feedback retry contains different content")

            return claim

        if claim["status"] != ClaimStatus.PENDING_REVIEW.value:
            raise ClaimStateError("Claim is not awaiting human review")

        # Store feedback before committing the database transition.
        reference = self._store_feedback(feedback)

        return self.repository.complete_review(
            feedback=feedback,
            feedback_reference=reference,
        )

    def get_feedback(
        self,
        claim_id: str,
    ) -> ReviewFeedback | None:
        claim = self.repository.get_claim(claim_id)

        if claim is None:
            raise ClaimStateError(f"Claim {claim_id} is not registered")

        reference_data = claim.get("feedback_reference")

        if reference_data is None:
            return None

        reference = S3ObjectReference.model_validate(reference_data)

        payload = self.storage.download_json(reference)

        feedback = ReviewFeedback.model_validate(payload)

        if feedback.claim_id != claim_id:
            raise ClaimStateError("Stored feedback belongs to a different claim")

        return feedback
