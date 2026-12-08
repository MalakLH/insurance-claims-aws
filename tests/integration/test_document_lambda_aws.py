import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from botocore.config import Config

from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.core.aws import get_aws_session
from src.core.storage import S3Storage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

FUNCTION_NAME = "insurance-claims-document-processor"

DATASET_DIR = Path("data/generated/dataset")

OUTPUT_DIR = Path("data/generated/lambda_smoke")

POLL_INTERVAL_SECONDS = 3

POLL_TIMEOUT_SECONDS = 300


@pytest.fixture(scope="module")
def lambda_client():
    return get_aws_session().client(
        "lambda",
        config=Config(
            connect_timeout=10,
            read_timeout=200,
            retries={
                "mode": "standard",
                "total_max_attempts": 1,
            },
        ),
    )


def find_complete_claim():
    for path in sorted((DATASET_DIR / "claims").glob("*/ground_truth.json")):
        ground_truth = json.loads(path.read_text(encoding="utf-8"))

        if ground_truth["scenario"] == "complete":
            return path.parent, ground_truth

    raise AssertionError(
        "No complete synthetic claim found. "
        "Generate the dataset before running this test."
    )


def invoke_document_lambda(
    client,
    event: dict[str, Any],
) -> dict[str, Any]:
    response = client.invoke(
        FunctionName=FUNCTION_NAME,
        InvocationType="RequestResponse",
        Payload=json.dumps(event).encode("utf-8"),
    )

    stream = response["Payload"]

    try:
        raw_payload = stream.read().decode("utf-8")
    finally:
        stream.close()

    assert response["StatusCode"] == 200, response

    assert "FunctionError" not in response, f"Lambda execution failed: {raw_payload}"

    payload = json.loads(raw_payload)

    assert isinstance(payload, dict)

    return payload


def wait_for_textract(
    client,
    job_id: str,
) -> dict[str, Any]:
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        result = invoke_document_lambda(
            client,
            {
                "action": "poll",
                "job_id": job_id,
            },
        )

        assert result["job_id"] == job_id

        status = result["status"]

        print("Textract status:", status)

        if status == "SUCCEEDED":
            return result

        if status in {"FAILED", "PARTIAL_SUCCESS"}:
            pytest.fail(f"Unexpected terminal Textract status: {result}")

        assert status == "IN_PROGRESS", result

        remaining = deadline - time.monotonic()

        if remaining > 0:
            time.sleep(min(POLL_INTERVAL_SECONDS, remaining))

    pytest.fail(
        f"Textract job {job_id} did not complete within {POLL_TIMEOUT_SECONDS} seconds"
    )


def test_deployed_document_lambda_pipeline(lambda_client):
    started_at = time.perf_counter()

    claim_dir, ground_truth = find_complete_claim()

    claim_id = ground_truth["claim_id"]

    document_path = claim_dir / "claim.pdf"

    assert document_path.is_file()

    storage = S3Storage()

    execution_id = f"lambda-smoke-{uuid4()}"

    prefix = f"smoke/lambda/{execution_id}"

    # --------------------------------------------------
    # 1. Upload a real synthetic claim document
    # --------------------------------------------------

    document = storage.upload_file(
        document_path,
        f"{prefix}/claim.pdf",
    )

    assert document.version_id is not None

    assert storage.object_exists(document)

    print("\n--- Uploaded document ---")
    print("Claim:", claim_id)
    print("S3 URI:", document.uri)
    print("Version:", document.version_id)
    print("Execution ID:", execution_id)

    # --------------------------------------------------
    # 2. Start real Textract analysis through Lambda
    # --------------------------------------------------

    start_event = {
        "action": "start",
        "claim_id": claim_id,
        "document": document.model_dump(mode="json"),
        "execution_id": execution_id,
    }

    extraction_started_at = time.perf_counter()

    start_result = invoke_document_lambda(
        lambda_client,
        start_event,
    )

    assert start_result["claim_id"] == claim_id
    assert start_result["status"] == "SUBMITTED"

    job_id = start_result["job_id"]

    assert isinstance(job_id, str)
    assert job_id

    print("\n--- Lambda start ---")
    print("Job ID:", job_id)
    print("Status:", start_result["status"])

    # --------------------------------------------------
    # 3. Verify Textract submission idempotency
    # --------------------------------------------------

    retry_result = invoke_document_lambda(
        lambda_client,
        start_event,
    )

    assert retry_result["status"] == "SUBMITTED"
    assert retry_result["claim_id"] == claim_id
    assert retry_result["job_id"] == job_id

    print("\n--- Idempotency verification ---")
    print("Original job:", job_id)
    print("Retried job:", retry_result["job_id"])
    print("Same job ID: YES")

    # --------------------------------------------------
    # 4. Poll through Lambda until Textract completes
    # --------------------------------------------------

    print("\n--- Lambda polling ---")

    poll_result = wait_for_textract(
        lambda_client,
        job_id,
    )

    assert poll_result["status"] == "SUCCEEDED"

    extraction_ms = round((time.perf_counter() - extraction_started_at) * 1000)

    # --------------------------------------------------
    # 5. Finalize through the deployed Lambda
    # --------------------------------------------------

    finalize_started_at = time.perf_counter()

    finalize_result = invoke_document_lambda(
        lambda_client,
        {
            "action": "finalize",
            "claim_id": claim_id,
            "job_id": job_id,
        },
    )

    finalize_ms = round((time.perf_counter() - finalize_started_at) * 1000)

    assert finalize_result["claim_id"] == claim_id
    assert finalize_result["job_id"] == job_id
    assert finalize_result["status"] == "success"

    result = DocumentResult.model_validate(finalize_result["document_result"])

    assert result.claim_id == claim_id

    print("\n--- Lambda finalize ---")
    print("Status:", result.status.value)
    print("Confidence:", result.overall_confidence)
    print("Missing fields:", result.missing_fields)
    print("Warnings:", result.warnings)

    # --------------------------------------------------
    # 6. Verify persisted raw Textract results
    # --------------------------------------------------

    assert result.raw_result is not None

    raw_reference = result.raw_result

    expected_prefix = f"claims/{claim_id}/results/documents/{job_id}"

    assert raw_reference.bucket == document.bucket
    assert raw_reference.version_id is not None

    assert raw_reference.key == (f"{expected_prefix}/raw_textract.json")

    assert storage.object_exists(raw_reference)

    raw_responses = storage.download_json(raw_reference)

    assert isinstance(raw_responses, list)
    assert raw_responses

    assert raw_responses[0]["JobStatus"] == "SUCCEEDED"

    block_count = sum(len(response.get("Blocks", [])) for response in raw_responses)

    assert block_count > 0

    print("\n--- Raw result persistence ---")
    print("S3 URI:", raw_reference.uri)
    print("Response batches:", len(raw_responses))
    print("Total blocks:", block_count)

    # --------------------------------------------------
    # 7. Verify persisted normalized document result
    # --------------------------------------------------

    result_reference = S3ObjectReference.model_validate(
        finalize_result["result_reference"]
    )

    assert result_reference.bucket == document.bucket
    assert result_reference.version_id is not None

    assert result_reference.key == (f"{expected_prefix}/document_result.json")

    assert storage.object_exists(result_reference)

    persisted_result = storage.download_json(result_reference)

    assert persisted_result == result.model_dump(mode="json")

    print("\n--- Normalized result persistence ---")
    print("S3 URI:", result_reference.uri)
    print("Persisted result matches Lambda output: YES")

    # --------------------------------------------------
    # 8. Compare every field against ground truth
    # --------------------------------------------------

    actual_fields = result.fields.model_dump(mode="json")

    expected_fields = ground_truth["fields"]

    matches = 0

    print("\n--- Field comparison ---")

    for field, expected_value in expected_fields.items():
        actual_value = actual_fields.get(field)

        matched = actual_value == expected_value

        if matched:
            matches += 1

        print(
            f"{'MATCH' if matched else 'DIFF'} "
            f"{field}: "
            f"expected={expected_value!r}, "
            f"actual={actual_value!r}"
        )

    total_ms = round((time.perf_counter() - started_at) * 1000)

    # --------------------------------------------------
    # 9. Save evaluation artifacts locally
    # --------------------------------------------------

    output_dir = OUTPUT_DIR / claim_id / execution_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = {
        "claim_id": claim_id,
        "execution_id": execution_id,
        "job_id": job_id,
        "function_name": FUNCTION_NAME,
        "textract_status": poll_result["status"],
        "document_status": result.status.value,
        "idempotency_verified": True,
        "raw_persistence_verified": True,
        "result_persistence_verified": True,
        "exact_matches": matches,
        "total_fields": len(expected_fields),
        "overall_confidence": result.overall_confidence,
        "missing_fields": result.missing_fields,
        "warnings": result.warnings,
        "block_count": block_count,
        "extraction_and_polling_ms": extraction_ms,
        "finalize_invocation_ms": finalize_ms,
        "local_processing_ms": result.processing_time_ms,
        "total_pipeline_ms": total_ms,
        "document_reference": document.model_dump(mode="json"),
        "result_reference": result_reference.model_dump(mode="json"),
    }

    artifacts = {
        "start_result.json": start_result,
        "retry_result.json": retry_result,
        "poll_result.json": poll_result,
        "raw_textract.json": raw_responses,
        "document_result.json": result.model_dump(mode="json"),
        "evaluation_summary.json": summary,
    }

    for filename, payload in artifacts.items():
        (output_dir / filename).write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # --------------------------------------------------
    # 10. Final quality assertions
    # --------------------------------------------------

    print("\n--- Lambda integration summary ---")

    print(
        "Exact matches:",
        f"{matches}/{len(expected_fields)}",
    )

    print("Confidence:", result.overall_confidence)
    print("Extraction and polling:", extraction_ms, "ms")
    print("Finalize invocation:", finalize_ms, "ms")
    print("Local processing:", result.processing_time_ms, "ms")
    print("Total pipeline:", total_ms, "ms")
    print("Evaluation artifacts:", output_dir)

    assert actual_fields == expected_fields

    assert matches == len(expected_fields)

    assert result.missing_fields == []

    assert result.warnings == []

    assert result.overall_confidence is not None

    assert result.overall_confidence >= 0.95
