
"""Lightweight orchestration of fraud and severity scoring."""

import json
import os
from typing import Any
from uuid import uuid4

from pydantic import TypeAdapter

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.contracts.enums import ProcessingStatus
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.scoring_orchestration.duplicates import detect_duplicate_images

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)
IMAGE_LIST_ADAPTER = TypeAdapter(list[S3ObjectReference])

DEFAULT_SCORING_FUNCTION = "insurance-claims-scoring-fn"


class ScoringInvocationError(RuntimeError):
    """Raised when the scoring Lambda invocation fails."""


def validate_reference(
    reference: S3ObjectReference,
    prefix: str,
) -> None:
    """Validate ownership and versioning of an S3 reference."""

    settings = get_settings()

    if reference.bucket != settings.claims_bucket:
        raise ValueError("Unexpected S3 bucket")

    if (
        not reference.key.startswith(prefix)
        or reference.key == prefix
    ):
        raise ValueError("Object outside expected claim prefix")

    if "\\" in reference.key or any(
        part in {".", ".."}
        for part in reference.key.split("/")
    ):
        raise ValueError("Invalid S3 object key")

    if not reference.version_id or reference.version_id.strip() in {
        "",
        "null",
    }:
        raise ValueError("Object version ID is required")


def validate_images(
    claim_id: str,
    values: Any,
) -> list[S3ObjectReference]:
    """Validate submitted image references."""

    images = IMAGE_LIST_ADAPTER.validate_python(values)

    if not 1 <= len(images) <= 10:
        raise ValueError("Expected one to ten images")

    seen: set[tuple[str, str]] = set()

    for image in images:
        validate_reference(
            image,
            f"claims/{claim_id}/images/",
        )

        identity = (image.bucket, image.key)

        if identity in seen:
            raise ValueError("Duplicate image key")

        seen.add(identity)

    return images


def validate_vision_coverage(
    vision: VisionResult,
    images: list[S3ObjectReference],
) -> None:
    """Ensure vision results match the exact submitted images."""

    def identity(
        reference: S3ObjectReference,
    ) -> tuple[str, str, str | None]:
        return (
            reference.bucket,
            reference.key,
            reference.version_id,
        )

    expected = {
        identity(image)
        for image in images
    }

    actual = {
        identity(item.image)
        for item in vision.images
    }

    if len(vision.images) != len(images) or actual != expected:
        raise ValueError(
            "Vision result does not cover the exact submitted images"
        )

    if vision.status == ProcessingStatus.SUCCESS and any(
        item.status != ProcessingStatus.SUCCESS
        for item in vision.images
    ):
        raise ValueError("Inconsistent vision processing status")


def invoke_scoring_lambda(
    document: DocumentResult,
    vision: VisionResult,
) -> tuple[ScoringResult, dict[str, Any]]:
    """Invoke the existing ML Lambda and validate its response."""

    function_name = os.getenv(
        "SCORING_FUNCTION_NAME",
        DEFAULT_SCORING_FUNCTION,
    )

    if not function_name.strip():
        raise ValueError("Scoring function name is required")

    payload = {
        "claim": document.fields.model_dump(mode="json"),
        "vision_result": vision.model_dump(mode="json"),
    }

    response = get_aws_client("lambda").invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(
            payload,
            allow_nan=False,
        ).encode("utf-8"),
    )

    stream = response["Payload"]

    try:
        raw_payload = stream.read()
    finally:
        stream.close()

    if response.get("StatusCode") != 200:
        raise ScoringInvocationError(
            "Unexpected Lambda invocation status"
        )

    if response.get("FunctionError"):
        raise ScoringInvocationError(
            "Scoring Lambda execution failed: "
            f"{raw_payload.decode(errors='replace')[:1000]}"
        )

    envelope = json.loads(raw_payload)

    if not isinstance(envelope, dict):
        raise ScoringInvocationError(
            "Invalid scoring Lambda response"
        )

    if envelope.get("statusCode") != 200:
        raise ScoringInvocationError(
            f"Scoring Lambda returned status "
            f"{envelope.get('statusCode')}"
        )

    body = envelope.get("body")

    if not isinstance(body, str):
        raise ScoringInvocationError(
            "Expected serialized scoring response body"
        )

    result = ScoringResult.model_validate_json(body)

    if result.schema_version != "1.0":
        raise ValueError("Unsupported scoring schema version")

    if result.claim_id != vision.claim_id:
        raise ValueError("Scoring result claim ID mismatch")

    return result, envelope


def handle_score(
    event: dict[str, Any],
) -> dict[str, Any]:
    """Load processing results, score and persist the claim."""

    claim_id = CLAIM_ID_ADAPTER.validate_python(
        event["claim_id"]
    )

    images = validate_images(
        claim_id,
        event["images"],
    )

    document_reference = S3ObjectReference.model_validate(
        event["document_reference"]
    )

    vision_reference = S3ObjectReference.model_validate(
        event["vision_reference"]
    )

    validate_reference(
        document_reference,
        f"claims/{claim_id}/results/documents/",
    )

    validate_reference(
        vision_reference,
        f"claims/{claim_id}/results/vision/",
    )

    storage = S3Storage()

    document = DocumentResult.model_validate(
        storage.download_json(document_reference)
    )

    vision = VisionResult.model_validate(
        storage.download_json(vision_reference)
    )

    if document.schema_version != "1.0":
        raise ValueError("Unsupported document schema version")

    if vision.schema_version != "1.0":
        raise ValueError("Unsupported vision schema version")

    if document.claim_id != claim_id:
        raise ValueError("Document result claim ID mismatch")

    if vision.claim_id != claim_id:
        raise ValueError("Vision result claim ID mismatch")

    validate_vision_coverage(vision, images)

    duplicate_detected = detect_duplicate_images(
        images,
        storage,
    )

    scoring_id = uuid4().hex

    prefix = (
        f"claims/{claim_id}/results/scoring/{scoring_id}"
    )

    warnings: list[str] = []

    if document.status == ProcessingStatus.FAILED:
        warnings.append("Document processing failed")

    if vision.status == ProcessingStatus.FAILED:
        warnings.append("Vision processing failed")

    if document.fields.currency != "USD":
        warnings.append(
            "Fraud scoring requires USD; "
            "currency is unsupported or missing"
        )

    if document.fields.claimed_amount is None:
        warnings.append("Claimed amount is missing")

    if warnings:
        result = ScoringResult(
            claim_id=claim_id,
            status=ProcessingStatus.FAILED,
            duplicate_image_detected=duplicate_detected,
            warnings=warnings,
        )

    else:
        result, raw_response = invoke_scoring_lambda(
            document,
            vision,
        )

        raw_reference = storage.upload_json(
            raw_response,
            f"{prefix}/raw_scoring.json",
        )

        validate_reference(
            raw_reference,
            f"{prefix}/",
        )

        result.raw_result = raw_reference

        # Replace the existing ML service's duplicate detection stub
        # with the result of the actual image content comparison.
        result.duplicate_image_detected = duplicate_detected

    result_reference = storage.upload_json(
        result.model_dump(mode="json"),
        f"{prefix}/scoring_result.json",
    )

    validate_reference(
        result_reference,
        f"{prefix}/",
    )

    return {
        "claim_id": claim_id,
        "scoring_id": scoring_id,
        "status": result.status.value,
        "duplicate_image_detected": duplicate_detected,
        "result_reference": result_reference.model_dump(
            mode="json"
        ),
    }


def lambda_handler(
    event: dict[str, Any],
    context: Any,
) -> dict[str, Any]:
    """Dispatch scoring orchestration operations."""

    action = event.get("action")

    if action == "score":
        return handle_score(event)

    raise ValueError(f"Unsupported scoring action: {action}")
