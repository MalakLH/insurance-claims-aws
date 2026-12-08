
import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.enums import ProcessingStatus
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.storage import S3Storage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

FUNCTION_NAME = os.getenv(
    "VISION_ORCHESTRATOR_FUNCTION",
    "insurance-claims-vision-orchestrator",
)

SMOKE_DIR = Path("data/generated/vision_smoke")

POLL_INTERVAL_SECONDS = 3
POLL_TIMEOUT_SECONDS = 450


def invoke_lambda(event: dict[str, Any]) -> dict[str, Any]:
    """Invoke the actual deployed AWS Lambda."""

    client = get_aws_client("lambda")

    started = time.monotonic()

    response = client.invoke(
        FunctionName=FUNCTION_NAME,
        InvocationType="RequestResponse",
        Payload=json.dumps(event).encode("utf-8"),
    )

    with response["Payload"] as stream:
        raw_payload = stream.read()

    elapsed = time.monotonic() - started

    assert response["StatusCode"] == 200

    if response.get("FunctionError"):
        pytest.fail(
            f"Lambda {event['action']} failed: "
            f"{raw_payload.decode(errors='replace')}"
        )

    result = json.loads(raw_payload)

    assert isinstance(result, dict)

    print(
        f"Lambda {event['action']}: "
        f"{elapsed:.2f}s | "
        f"status={result.get('status')}"
    )

    return result


def test_deployed_vision_lambda():
    storage = S3Storage()

    # Reuse the images from the successful adapter test.
    baseline = VisionResult.model_validate_json(
        (SMOKE_DIR / "orchestration_result.json").read_text(
            encoding="utf-8"
        )
    )

    claim_id = baseline.claim_id

    images = [
        item.image.model_dump(mode="json")
        for item in baseline.images
    ]

    assert len(images) == 2

    for image in images:
        reference = S3ObjectReference.model_validate(image)

        assert reference.version_id
        assert storage.object_exists(reference)

    execution_id = f"lambda-it-{uuid4().hex}"

    started_at = time.monotonic()

    print(f"\nFunction: {FUNCTION_NAME}")
    print(f"Claim ID: {claim_id}")
    print(f"Images: {len(images)}")

    # -----------------------------------------------
    # 1. START
    # -----------------------------------------------

    print("\n[1/3] Starting inference through Lambda")

    start = invoke_lambda(
        {
            "action": "start",
            "claim_id": claim_id,
            "execution_id": execution_id,
            "images": images,
        }
    )

    assert start["claim_id"] == claim_id
    assert start["status"] == "SUBMITTED"
    assert start["inference_id"]
    assert start["output_location"]
    assert start["failure_location"]

    input_reference = S3ObjectReference.model_validate(
        start["input_reference"]
    )

    assert input_reference.version_id

    submitted_request = storage.download_json(
        input_reference
    )

    assert submitted_request["claim_id"] == claim_id
    assert submitted_request["images"] == images

    print(f"Inference ID: {start['inference_id']}")

    # -----------------------------------------------
    # 2. POLL
    # -----------------------------------------------

    print("\n[2/3] Polling inference through Lambda")

    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    poll_count = 0

    while time.monotonic() < deadline:
        poll_count += 1

        poll = invoke_lambda(
            {
                "action": "poll",
                "output_location": start["output_location"],
                "failure_location": start["failure_location"],
            }
        )

        status = poll["status"]

        if status == "FAILED":
            failure_reference = (
                S3ObjectReference.model_validate(
                    poll["failure_reference"]
                )
            )

            failure = storage.download_bytes(
                failure_reference
            )

            pytest.fail(
                failure.decode(errors="replace")
            )

        if status == "SUCCEEDED":
            break

        assert status == "IN_PROGRESS"

        time.sleep(POLL_INTERVAL_SECONDS)

    else:
        pytest.fail("Vision inference polling timed out")

    output_reference = S3ObjectReference.model_validate(
        poll["output_reference"]
    )

    assert output_reference.version_id
    assert storage.object_exists(output_reference)

    # -----------------------------------------------
    # 3. FINALIZE
    # -----------------------------------------------

    print("\n[3/3] Finalizing inference through Lambda")

    final = invoke_lambda(
        {
            "action": "finalize",
            "claim_id": claim_id,
            "images": images,
            "inference_id": start["inference_id"],
            "output_location": start["output_location"],
            "output_reference": poll["output_reference"],
        }
    )

    assert final["claim_id"] == claim_id
    assert final["status"] == "success"

    result_reference = S3ObjectReference.model_validate(
        final["result_reference"]
    )

    assert result_reference.version_id
    assert storage.object_exists(result_reference)

    expected_key = (
        f"claims/{claim_id}/results/vision/"
        f"{start['inference_id']}/vision_result.json"
    )

    assert result_reference.key == expected_key

    result = VisionResult.model_validate(
        storage.download_json(result_reference)
    )

    # -----------------------------------------------
    # 4. VALIDATE PERSISTED RESULT
    # -----------------------------------------------

    assert result.claim_id == claim_id
    assert result.schema_version == "1.0"
    assert result.status == ProcessingStatus.SUCCESS
    assert result.model_version == baseline.model_version
    assert result.raw_result == output_reference
    assert len(result.images) == len(baseline.images)
    assert not result.warnings

    baseline_by_key = {
        item.image.key: item
        for item in baseline.images
    }

    total_detections = 0

    for item in result.images:
        expected = baseline_by_key[item.image.key]

        assert item.image == expected.image
        assert item.status == ProcessingStatus.SUCCESS
        assert not item.warnings

        assert len(item.detections) == len(
            expected.detections
        )

        actual_types = sorted(
            detection.damage_type.value
            for detection in item.detections
        )

        expected_types = sorted(
            detection.damage_type.value
            for detection in expected.detections
        )

        assert actual_types == expected_types

        total_detections += len(item.detections)

        print(
            f"Image: {item.image.key} | "
            f"Detections: {actual_types}"
        )

    assert result.overall_confidence is not None
    assert baseline.overall_confidence is not None

    assert result.overall_confidence == pytest.approx(
        baseline.overall_confidence,
        abs=0.01,
    )

    elapsed = time.monotonic() - started_at

    output_path = SMOKE_DIR / "lambda_vision_result.json"

    output_path.write_text(
        json.dumps(
            result.model_dump(mode="json"),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("REAL AWS VISION LAMBDA TEST PASSED")
    print("=" * 60)

    print(f"Function: {FUNCTION_NAME}")
    print(f"Claim ID: {claim_id}")
    print(f"Images processed: {len(result.images)}")
    print(f"Total detections: {total_detections}")
    print(f"Confidence: {result.overall_confidence:.4f}")
    print(f"Model processing: {result.processing_time_ms} ms")
    print(f"Polling attempts: {poll_count}")
    print(f"Total duration: {elapsed:.2f}s")
    print(f"Result key: {result_reference.key}")
    print(f"Result version: {result_reference.version_id}")
    print(f"Local result: {output_path}")
