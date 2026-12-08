
"""Finalize insurance claim processing and persist routing results."""

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter

from src.contracts.claim import ClaimId, ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.decision import ClaimDecision
from src.contracts.document import DocumentResult
from src.contracts.enums import ClaimStatus
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.genai.summary import generate_claim_summary
from src.ingestion.repository import (
    ClaimRepository,
    ClaimStateError,
)
from src.routing.engine import RoutingEngine

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)

COMPLETED_STATUSES = {
    ClaimStatus.FAST_TRACKED.value,
    ClaimStatus.PENDING_REVIEW.value,
    ClaimStatus.REVIEWED.value,
}

RESULT_FIELDS = {
    "document_reference": "document_result_reference",
    "vision_reference": "vision_result_reference",
    "scoring_reference": "scoring_result_reference",
}


def require_string(
    event: dict[str, Any],
    name: str,
) -> str:
    value = event.get(name)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")

    return value


def validate_reference(
    claim_id: str,
    value: Any,
) -> S3ObjectReference:
    reference = S3ObjectReference.model_validate(value)

    if reference.bucket != get_settings().claims_bucket:
        raise ValueError("Unexpected result bucket")

    if not reference.key.startswith(
        f"claims/{claim_id}/results/"
    ):
        raise ValueError("Unexpected result key")

    if (
        not reference.version_id
        or not reference.version_id.strip()
        or reference.version_id == "null"
    ):
        raise ValueError("Result reference must be versioned")

    return reference


def load_result[T: BaseModel](
    storage: S3Storage,
    claim_id: str,
    reference: S3ObjectReference | None,
    model: type[T],
) -> T | None:
    if reference is None:
        return None

    payload = storage.download_json(reference)

    if not isinstance(payload, dict):
        raise ValueError("Invalid persisted result")

    if payload.get("claim_id") != claim_id:
        raise ValueError("Result claim ID mismatch")

    if payload.get("schema_version") != "1.0":
        raise ValueError("Unsupported result schema version")

    return model.model_validate(payload)


def get_processing_record(
    repository: ClaimRepository,
    claim_id: str,
    execution_arn: str,
) -> dict[str, Any]:
    record = repository.get_claim(claim_id)

    if record is None:
        raise ClaimStateError(
            f"Claim {claim_id} is not registered"
        )

    if record.get("execution_arn") != execution_arn:
        raise ClaimStateError(
            f"Execution conflict for claim {claim_id}"
        )

    return record


def build_output(
    record: dict[str, Any],
) -> dict[str, Any]:
    return {
        "claim_id": record["claim_id"],
        "status": record["status"],
        "decision": record["decision"],
        "reasons": record["decision_reasons"],
        "decision_reference": record["decision_reference"],
        "summary_reference": record["summary_reference"],
    }


def recover_completed(
    record: dict[str, Any],
    references: dict[str, S3ObjectReference | None],
) -> dict[str, Any]:
    """Recover a committed result without generating a new decision."""

    for event_field, record_field in RESULT_FIELDS.items():
        expected = references[event_field]
        actual = record.get(record_field)

        if expected is None:
            if actual is not None:
                raise ClaimStateError(
                    f"Conflicting result: {event_field}"
                )

        elif actual != expected.model_dump(
            mode="json",
            exclude_none=True,
        ):
            raise ClaimStateError(
                f"Conflicting result: {event_field}"
            )

    if not record.get("decision_reference"):
        raise ClaimStateError(
            "Completed claim has no decision reference"
        )

    if not record.get("summary_reference"):
        raise ClaimStateError(
            "Completed claim has no summary reference"
        )

    return build_output(record)


def handle_finalize(
    event: dict[str, Any],
) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(
        event.get("claim_id")
    )

    execution_arn = require_string(
        event,
        "execution_arn",
    )

    references = {
        name: (
            validate_reference(claim_id, event[name])
            if event.get(name) is not None
            else None
        )
        for name in RESULT_FIELDS
    }

    repository = ClaimRepository()

    record = get_processing_record(
        repository,
        claim_id,
        execution_arn,
    )

    if record["status"] in COMPLETED_STATUSES:
        return recover_completed(record, references)

    if record["status"] != ClaimStatus.PROCESSING.value:
        raise ClaimStateError(
            f"Cannot finalize claim from {record['status']}"
        )

    storage = S3Storage()

    document = load_result(
        storage,
        claim_id,
        references["document_reference"],
        DocumentResult,
    )

    vision = load_result(
        storage,
        claim_id,
        references["vision_reference"],
        VisionResult,
    )

    scoring = load_result(
        storage,
        claim_id,
        references["scoring_reference"],
        ScoringResult,
    )

    decision: ClaimDecision = RoutingEngine().evaluate(
        claim_id=claim_id,
        document=document,
        vision=vision,
        scoring=scoring,
    )

    summary = generate_claim_summary(
        decision=decision,
        document=document,
        vision=vision,
        scoring=scoring,
    )

    finalization_id = uuid4().hex

    prefix = (
        f"claims/{claim_id}/results/"
        f"finalization/{finalization_id}"
    )

    decision_reference = storage.upload_json(
        decision.model_dump(mode="json"),
        f"{prefix}/decision.json",
    )

    summary_reference = storage.upload_json(
        {
            "schema_version": "1.0",
            "claim_id": claim_id,
            "method": "deterministic",
            "policy_version": decision.policy_version,
            "decision": decision.decision.value,
            "generated_at": decision.decided_at.isoformat(),
            "summary": summary,
        },
        f"{prefix}/summary.json",
    )

    validate_reference(
        claim_id,
        decision_reference.model_dump(mode="json"),
    )

    validate_reference(
        claim_id,
        summary_reference.model_dump(mode="json"),
    )

    try:
        updated = repository.complete_processing(
            decision=decision,
            execution_arn=execution_arn,
            decision_reference=decision_reference,
            document_reference=references[
                "document_reference"
            ],
            vision_reference=references[
                "vision_reference"
            ],
            scoring_reference=references[
                "scoring_reference"
            ],
            summary_reference=summary_reference,
        )

    except ClaimStateError:
        # Another invocation may have committed first.
        updated = get_processing_record(
            repository,
            claim_id,
            execution_arn,
        )

        if updated["status"] not in COMPLETED_STATUSES:
            raise

        return recover_completed(
            updated,
            references,
        )

    return build_output(updated)


def handle_failure(
    event: dict[str, Any],
) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(
        event.get("claim_id")
    )

    execution_arn = require_string(
        event,
        "execution_arn",
    )

    error_code = require_string(
        event,
        "error_code",
    )

    error_message = require_string(
        event,
        "error_message",
    )

    repository = ClaimRepository()

    record = get_processing_record(
        repository,
        claim_id,
        execution_arn,
    )

    # A delayed failure must never overwrite a committed decision.
    if record["status"] in COMPLETED_STATUSES:
        return {
            "claim_id": claim_id,
            "status": record["status"],
            "failure_recorded": False,
        }

    try:
        updated = repository.mark_failed(
            claim_id=claim_id,
            execution_arn=execution_arn,
            error_code=error_code,
            error_message=error_message,
        )

    except ClaimStateError:
        updated = get_processing_record(
            repository,
            claim_id,
            execution_arn,
        )

        if updated["status"] not in COMPLETED_STATUSES:
            raise

        return {
            "claim_id": claim_id,
            "status": updated["status"],
            "failure_recorded": False,
        }

    return {
        "claim_id": claim_id,
        "status": updated["status"],
        "failure_recorded": True,
        "error_code": updated["error_code"],
    }


def handle_start_processing(
    event: dict[str, Any],
) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(
        event.get("claim_id")
    )

    execution_arn = require_string(
        event,
        "execution_arn",
    )

    reference = S3ObjectReference.model_validate(
        event.get("manifest_reference")
    )

    if reference.bucket != get_settings().claims_bucket:
        raise ValueError("Unexpected manifest bucket")

    if reference.key != f"claims/{claim_id}/manifest.json":
        raise ValueError("Unexpected manifest key")

    if (
        not reference.version_id
        or reference.version_id.strip() in {"", "null"}
    ):
        raise ValueError("Manifest version is required")

    manifest = ClaimManifest.model_validate(
        S3Storage().download_json(reference)
    )

    if manifest.schema_version != "1.0":
        raise ValueError("Unsupported manifest schema")

    if manifest.claim_id != claim_id:
        raise ValueError("Manifest claim ID mismatch")

    repository = ClaimRepository()

    record = repository.mark_processing(
        claim_id=claim_id,
        manifest_reference=reference,
        execution_arn=execution_arn,
    )

    if record["status"] != ClaimStatus.PROCESSING.value:
        raise ClaimStateError(
            f"Cannot start processing from {record['status']}"
        )

    return {
        "claim_id": claim_id,
        "status": record["status"],
        "document": manifest.document.model_dump(
            mode="json"
        ),
        "images": [
            image.model_dump(mode="json")
            for image in manifest.images
        ],
    }

def lambda_handler(
    event: dict[str, Any],
    context: Any,
) -> dict[str, Any]:
    action = event.get("action")

    if action == "start_processing":
        return handle_start_processing(event)

    if action == "finalize":
        return handle_finalize(event)

    if action == "fail":
        return handle_failure(event)

    raise ValueError(
        f"Unsupported finalization action: {action}"
    )
