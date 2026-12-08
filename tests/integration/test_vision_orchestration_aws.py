
import json
import time
from pathlib import Path
from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.enums import ProcessingStatus
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.vision_orchestration.handler import lambda_handler

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

SMOKE_DIRECTORY = Path("data/generated/vision_smoke")
POLL_INTERVAL_SECONDS = 3
POLL_TIMEOUT_SECONDS = 450


def load_source_reference(filename: str) -> S3ObjectReference:
    payload = json.loads(
        (SMOKE_DIRECTORY / filename).read_text()
    )

    reference = S3ObjectReference.model_validate(
        payload["images"][0]
    )

    assert reference.version_id

    return reference


def copy_claim_image(
    source: S3ObjectReference,
    claim_id: str,
    index: int,
) -> S3ObjectReference:
    """Copy an exact existing S3 version into a test claim."""

    settings = get_settings()
    s3 = get_aws_client("s3")

    key = f"claims/{claim_id}/images/damage_{index:02d}.jpg"

    response = s3.copy_object(
        Bucket=settings.claims_bucket,
        Key=key,
        CopySource={
            "Bucket": source.bucket,
            "Key": source.key,
            "VersionId": source.version_id,
        },
    )

    version_id = response.get("VersionId")

    assert version_id
    assert version_id != "null"

    return S3ObjectReference(
        bucket=settings.claims_bucket,
        key=key,
        version_id=version_id,
    )


def test_real_vision_orchestration():
    settings = get_settings()

    assert settings.claims_bucket
    assert settings.vision_endpoint_name

    sagemaker = get_aws_client("sagemaker")

    endpoint = sagemaker.describe_endpoint(
        EndpointName=settings.vision_endpoint_name,
    )

    assert endpoint["EndpointStatus"] == "InService"

    claim_id = f"VISION-IT-{uuid4().hex}"
    execution_id = f"integration-{uuid4().hex}"

    storage = S3Storage()

    started_at = time.monotonic()

    print(f"\nClaim ID: {claim_id}")
    print(f"Endpoint: {settings.vision_endpoint_name}")

    # Reuse the two previously validated image versions.
    source_one = load_source_reference("s3_request.json")
    source_two = load_source_reference("s3_request_v2.json")

    assert source_one.version_id != source_two.version_id

    images = [
        copy_claim_image(source_one, claim_id, 1),
        copy_claim_image(source_two, claim_id, 2),
    ]

    # Verify that the exact source bytes were preserved.
    assert storage.download_bytes(images[0]) == (
        storage.download_bytes(source_one)
    )
    assert storage.download_bytes(images[1]) == (
        storage.download_bytes(source_two)
    )

    image_payload = [
        image.model_dump(mode="json")
        for image in images
    ]

    print("\n[1/4] Test images prepared")

    # START
    start_result = lambda_handler(
        {
            "action": "start",
            "claim_id": claim_id,
            "execution_id": execution_id,
            "images": image_payload,
        },
        None,
    )

    assert start_result["claim_id"] == claim_id
    assert start_result["status"] == "SUBMITTED"
    assert start_result["inference_id"]
    assert start_result["output_location"]
    assert start_result["failure_location"]

    input_reference = S3ObjectReference.model_validate(
        start_result["input_reference"]
    )

    assert input_reference.version_id

    submitted_request = storage.download_json(
        input_reference
    )

    assert submitted_request["claim_id"] == claim_id
    assert submitted_request["images"] == image_payload

    print("\n[2/4] SageMaker inference submitted")
    print(f"Inference ID: {start_result['inference_id']}")

    # POLL
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    poll_count = 0

    while time.monotonic() < deadline:
        poll_count += 1

        poll_result = lambda_handler(
            {
                "action": "poll",
                "output_location": start_result[
                    "output_location"
                ],
                "failure_location": start_result[
                    "failure_location"
                ],
            },
            None,
        )

        status = poll_result["status"]

        print(f"Poll {poll_count}: {status}")

        if status == "FAILED":
            failure_reference = (
                S3ObjectReference.model_validate(
                    poll_result["failure_reference"]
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
        pytest.fail(
            "SageMaker inference exceeded polling timeout"
        )

    output_reference = S3ObjectReference.model_validate(
        poll_result["output_reference"]
    )

    assert output_reference.version_id

    print("\n[3/4] SageMaker inference completed")

    # FINALIZE
    final_result = lambda_handler(
        {
            "action": "finalize",
            "claim_id": claim_id,
            "images": image_payload,
            "inference_id": start_result["inference_id"],
            "output_location": start_result[
                "output_location"
            ],
            "output_reference": poll_result[
                "output_reference"
            ],
        },
        None,
    )

    assert final_result["claim_id"] == claim_id
    assert final_result["status"] == "success"

    result_reference = S3ObjectReference.model_validate(
        final_result["result_reference"]
    )

    assert result_reference.version_id
    assert storage.object_exists(result_reference)

    expected_key = (
        f"claims/{claim_id}/results/vision/"
        f"{start_result['inference_id']}/vision_result.json"
    )

    assert result_reference.key == expected_key

    # Read the persisted result back from S3.
    result = VisionResult.model_validate(
        storage.download_json(result_reference)
    )

    assert result.claim_id == claim_id
    assert result.schema_version == "1.0"
    assert result.status == ProcessingStatus.SUCCESS
    assert result.model_version == "yolo_cardd_v1"
    assert result.raw_result == output_reference
    assert len(result.images) == 2
    assert not result.warnings

    results_by_key = {
        item.image.key: item
        for item in result.images
    }

    for image in images:
        analysis = results_by_key[image.key]

        assert analysis.image == image
        assert analysis.status == ProcessingStatus.SUCCESS
        assert analysis.detections
        assert not analysis.warnings

    first_analysis = results_by_key[images[0].key]
    second_analysis = results_by_key[images[1].key]

    first_damage_types = {
        detection.damage_type.value
        for detection in first_analysis.detections
    }

    second_damage_types = {
        detection.damage_type.value
        for detection in second_analysis.detections
    }

    assert first_damage_types == {"tire_flat"}
    assert "glass_shatter" in second_damage_types

    assert result.overall_confidence is not None

    elapsed = time.monotonic() - started_at

    total_detections = sum(
        len(item.detections)
        for item in result.images
    )

    print("\n[4/4] Vision result finalized and persisted")

    print("\n" + "=" * 60)
    print("REAL AWS VISION ORCHESTRATION TEST PASSED")
    print("=" * 60)

    print(f"Claim ID: {claim_id}")
    print(f"Images processed: {len(result.images)}")
    print(f"Total detections: {total_detections}")
    print(f"First image damage: {first_damage_types}")
    print(f"Second image damage: {second_damage_types}")
    print(f"Overall confidence: {result.overall_confidence:.4f}")
    print(f"Model processing: {result.processing_time_ms} ms")
    print(f"Polling attempts: {poll_count}")
    print(f"Total duration: {elapsed:.2f}s")
    print(f"Result key: {result_reference.key}")
    print(f"Result version: {result_reference.version_id}")

    SMOKE_DIRECTORY.mkdir(parents=True, exist_ok=True)

    output_path = (
        SMOKE_DIRECTORY / "orchestration_result.json"
    )

    output_path.write_text(
        json.dumps(
            result.model_dump(mode="json"),
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Local result: {output_path}")
