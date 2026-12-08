
import json
import time
from pathlib import Path
from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.contracts.enums import ProcessingStatus
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.scoring_orchestration.handler import lambda_handler

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

VISION_BASELINE = Path(
    "data/generated/vision_smoke/lambda_vision_result.json"
)

OUTPUT_DIRECTORY = Path(
    "data/generated/scoring_orchestration_smoke"
)


def copy_image(
    source: S3ObjectReference,
    claim_id: str,
    index: int,
) -> S3ObjectReference:
    """Copy an exact image version into a new test claim."""

    settings = get_settings()

    assert source.version_id

    key = f"claims/{claim_id}/images/damage_{index:02d}.jpg"

    response = get_aws_client("s3").copy_object(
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


def prepare_claim(
    scenario: str,
    currency: str,
    duplicate: bool,
) -> dict:
    """Prepare isolated S3 fixtures for scoring integration."""

    storage = S3Storage()

    baseline = VisionResult.model_validate_json(
        VISION_BASELINE.read_text(encoding="utf-8")
    )

    assert baseline.status == ProcessingStatus.SUCCESS
    assert len(baseline.images) == 2

    claim_id = f"SCORE-IT-{uuid4().hex}"

    first_source = baseline.images[0]

    second_source = (
        baseline.images[0]
        if duplicate
        else baseline.images[1]
    )

    sources = [first_source, second_source]

    images = []
    analyses = []

    for index, source in enumerate(sources, start=1):
        image = copy_image(
            source.image,
            claim_id,
            index,
        )

        assert storage.download_bytes(image) == (
            storage.download_bytes(source.image)
        )

        analysis = source.model_copy(deep=True)
        analysis.image = image

        images.append(image)
        analyses.append(analysis)

    # Reuse real predictions for the exact copied image bytes.
    # This is a controlled fixture, not a new YOLO invocation.
    vision = baseline.model_copy(deep=True)

    vision.claim_id = claim_id
    vision.images = analyses
    vision.raw_result = None
    vision.processing_time_ms = 0

    confidences = [
        detection.confidence
        for analysis in analyses
        for detection in analysis.detections
    ]

    vision.overall_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else None
    )

    fields = {
        "external_claim_number": f"EXT-{claim_id}",
        "policy_number": "POL-TEST-001",
        "claimant_name": "Integration Test",
        "accident_date": "2026-11-15",
        "date_reported": "2026-11-16",
        "accident_location": "Chicago, IL",
        "accident_description": (
            "Vehicle damage reported after a road incident."
        ),
        "cause_of_loss": "Collision",
        "vehicle_make": "Toyota",
        "vehicle_model": "Corolla",
        "vehicle_year": 2022,
        "vehicle_color": "White",
        "registration_number": "TEST-001",
        "claimed_amount": 1500,
        "currency": currency,
        "police_report_available": True,
        "witness_available": False,
        "injuries_reported": False,
    }

    document = DocumentResult.model_validate(
        {
            "claim_id": claim_id,
            "status": "success",
            "fields": fields,
            "field_confidences": {
                name: 0.98 for name in fields
            },
            "overall_confidence": 0.98,
            "missing_fields": [],
            "warnings": [],
        }
    )

    document_reference = storage.upload_json(
        document.model_dump(mode="json"),
        (
            f"claims/{claim_id}/results/documents/"
            "integration-fixture/document_result.json"
        ),
    )

    vision_reference = storage.upload_json(
        vision.model_dump(mode="json"),
        (
            f"claims/{claim_id}/results/vision/"
            "integration-fixture/vision_result.json"
        ),
    )

    assert document_reference.version_id
    assert vision_reference.version_id

    event = {
        "action": "score",
        "claim_id": claim_id,
        "document_reference": document_reference.model_dump(
            mode="json"
        ),
        "vision_reference": vision_reference.model_dump(
            mode="json"
        ),
        "images": [
            image.model_dump(mode="json")
            for image in images
        ],
    }

    print(f"\nScenario: {scenario}")
    print(f"Claim ID: {claim_id}")
    print(f"Currency: {currency}")
    print(f"Expected duplicate: {duplicate}")

    return event


@pytest.mark.parametrize(
    (
        "scenario",
        "currency",
        "duplicate",
        "expected_status",
    ),
    [
        (
            "unique_images",
            "USD",
            False,
            ProcessingStatus.SUCCESS,
        ),
        (
            "duplicate_images",
            "USD",
            True,
            ProcessingStatus.SUCCESS,
        ),
        (
            "unsupported_currency",
            "EUR",
            False,
            ProcessingStatus.FAILED,
        ),
    ],
)
def test_real_scoring_orchestration(
    scenario,
    currency,
    duplicate,
    expected_status,
):
    storage = S3Storage()

    started_at = time.monotonic()

    event = prepare_claim(
        scenario,
        currency,
        duplicate,
    )

    scoring_started = time.monotonic()

    # This invokes the real scoring Lambda for supported inputs.
    output = lambda_handler(event, None)

    scoring_elapsed = time.monotonic() - scoring_started

    assert output["claim_id"] == event["claim_id"]
    assert output["status"] == expected_status.value
    assert output["duplicate_image_detected"] is duplicate
    assert output["scoring_id"]

    result_reference = S3ObjectReference.model_validate(
        output["result_reference"]
    )

    assert result_reference.version_id
    assert storage.object_exists(result_reference)

    expected_key = (
        f"claims/{event['claim_id']}/results/scoring/"
        f"{output['scoring_id']}/scoring_result.json"
    )

    assert result_reference.key == expected_key

    result = ScoringResult.model_validate(
        storage.download_json(result_reference)
    )

    assert result.claim_id == event["claim_id"]
    assert result.schema_version == "1.0"
    assert result.status == expected_status
    assert result.duplicate_image_detected is duplicate

    if expected_status == ProcessingStatus.SUCCESS:
        assert result.severity is not None
        assert result.fraud is not None
        assert result.raw_result is not None
        assert result.raw_result.version_id
        assert not result.warnings

        assert 0 <= result.severity.score <= 1
        assert 0 <= result.fraud.score <= 1

        assert storage.object_exists(result.raw_result)

        raw_response = storage.download_json(
            result.raw_result
        )

        assert raw_response["statusCode"] == 200

        raw_scoring = ScoringResult.model_validate_json(
            raw_response["body"]
        )

        assert raw_scoring.claim_id == result.claim_id
        assert raw_scoring.status == ProcessingStatus.SUCCESS
        assert raw_scoring.severity == result.severity
        assert raw_scoring.fraud == result.fraud

        # The original ML service has a duplicate detection stub.
        # The adapter must enrich that response.
        assert raw_scoring.duplicate_image_detected is None

        print(f"Fraud score: {result.fraud.score:.4f}")
        print(f"Fraud model: {result.fraud.model_version}")

        print(f"Severity score: {result.severity.score:.4f}")
        print(f"Severity level: {result.severity.level.value}")

        print(
            f"Severity model: "
            f"{result.severity.model_version}"
        )

        print(
            f"Model processing time: "
            f"{result.processing_time_ms} ms"
        )

    else:
        assert result.severity is None
        assert result.fraud is None
        assert result.raw_result is None

        assert any(
            "USD" in warning
            for warning in result.warnings
        )

        print(f"Warnings: {result.warnings}")

    elapsed = time.monotonic() - started_at

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIRECTORY / f"{scenario}.json"

    artifact = {
        "scenario": scenario,
        "event": event,
        "adapter_output": output,
        "scoring_result": result.model_dump(mode="json"),
        "scoring_duration_seconds": scoring_elapsed,
        "total_duration_seconds": elapsed,
    }

    output_path.write_text(
        json.dumps(artifact, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print(f"REAL AWS SCORING TEST PASSED: {scenario}")
    print("=" * 60)

    print(f"Status: {result.status.value}")
    print(f"Duplicate detected: {result.duplicate_image_detected}")
    print(f"Scoring duration: {scoring_elapsed:.2f}s")
    print(f"Total duration: {elapsed:.2f}s")
    print(f"Result key: {result_reference.key}")
    print(f"Result version: {result_reference.version_id}")
    print(f"Local artifact: {output_path}")
