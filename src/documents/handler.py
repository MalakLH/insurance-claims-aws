import hashlib
import json
from typing import Any

from pydantic import TypeAdapter

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.documents.processor import process_document
from src.documents.queries import build_analysis_options
from src.documents.textract_client import (
    TextractClient,
    TextractJobError,
)

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)


def build_request_token(
    claim_id: str,
    document: S3ObjectReference,
    execution_id: str,
) -> str:
    """Generate a stable token for retries within an execution."""
    payload = {
        "claim_id": claim_id,
        "document": document.model_dump(mode="json"),
        "execution_id": execution_id,
        "analysis_options": build_analysis_options(),
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def handle_start(event: dict[str, Any]) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(event["claim_id"])

    document = S3ObjectReference.model_validate(event["document"])

    settings = get_settings()

    if document.bucket != settings.claims_bucket:
        raise ValueError("Unexpected document bucket")

    if not document.version_id:
        raise ValueError("Document version ID is required")

    execution_id = event["execution_id"]

    if not isinstance(execution_id, str) or not execution_id:
        raise ValueError("Execution ID is required")

    token = build_request_token(
        claim_id,
        document,
        execution_id,
    )

    textract = TextractClient()

    job_id = textract.start_analysis(
        document,
        client_request_token=token,
    )

    return {
        "claim_id": claim_id,
        "job_id": job_id,
        "status": "SUBMITTED",
    }


def handle_poll(event: dict[str, Any]) -> dict[str, Any]:
    job_id = event["job_id"]

    textract = TextractClient()
    response = textract.get_job_status(job_id)

    status = response.get("JobStatus")

    if status not in {
        "IN_PROGRESS",
        "SUCCEEDED",
        "PARTIAL_SUCCESS",
        "FAILED",
    }:
        raise TextractJobError(f"Unexpected Textract status: {status}")

    return {
        "job_id": job_id,
        "status": status,
        "status_message": response.get("StatusMessage"),
    }


def handle_finalize(event: dict[str, Any]) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(event["claim_id"])

    job_id = event["job_id"]

    textract = TextractClient()
    storage = S3Storage()

    responses = textract.fetch_results(job_id)

    prefix = f"claims/{claim_id}/results/documents/{job_id}"

    raw_reference = storage.upload_json(
        responses,
        f"{prefix}/raw_textract.json",
    )

    result = process_document(
        claim_id=claim_id,
        textract_responses=responses,
        raw_result=raw_reference,
    )

    result_payload = result.model_dump(mode="json")

    result_reference = storage.upload_json(
        result_payload,
        f"{prefix}/document_result.json",
    )

    return {
        "claim_id": claim_id,
        "job_id": job_id,
        "status": result.status.value,
        "document_result": result_payload,
        "result_reference": result_reference.model_dump(mode="json"),
    }


def lambda_handler(
    event: dict[str, Any],
    context: Any,
) -> dict[str, Any]:
    """Dispatch document processing operations."""
    action = event.get("action")

    if action == "start":
        return handle_start(event)

    if action == "poll":
        return handle_poll(event)

    if action == "finalize":
        return handle_finalize(event)

    raise ValueError(f"Unsupported document action: {action}")
