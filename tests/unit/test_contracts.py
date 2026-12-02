import pytest
from pydantic import TypeAdapter, ValidationError

from src.contracts.claim import ClaimManifest
from src.contracts.common import (
    ConfidenceScore,
    S3ObjectReference,
)
from src.contracts.document import (
    DocumentResult,
    NormalizedClaimFields,
)
from src.contracts.enums import (
    ClaimStatus,
    DamageType,
    ProcessingStatus,
    RoutingDecision,
)
from src.contracts.vision import (
    BoundingBox,
    DamageDetection,
    ImageAnalysisResult,
    VisionResult,
)


def test_s3_reference_uri():
    reference = S3ObjectReference(
        bucket="claims-test-bucket",
        key="claims/CLM-001/claim.pdf",
    )

    assert reference.uri == ("s3://claims-test-bucket/claims/CLM-001/claim.pdf")


def test_s3_reference_rejects_empty_bucket():
    with pytest.raises(ValidationError):
        S3ObjectReference(
            bucket="",
            key="claim.pdf",
        )


def test_s3_reference_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        S3ObjectReference(
            bucket="claims-test-bucket",
            key="claim.pdf",
            unexpected_field="invalid",
        )


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_valid_confidence_score(value):
    adapter = TypeAdapter(ConfidenceScore)

    assert adapter.validate_python(value) == value


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_confidence_score(value):
    adapter = TypeAdapter(ConfidenceScore)

    with pytest.raises(ValidationError):
        adapter.validate_python(value)


def test_claim_status_serialization():
    assert ClaimStatus.SUBMITTED.value == "submitted"


def test_routing_decision_serialization():
    assert RoutingDecision.HUMAN_REVIEW.value == "human_review"


@pytest.fixture
def sample_document():
    return S3ObjectReference(
        bucket="claims-test-bucket",
        key="claims/CLM-001/documents/claim.pdf",
    )


@pytest.fixture
def sample_image():
    return S3ObjectReference(
        bucket="claims-test-bucket",
        key="claims/CLM-001/images/damage.jpg",
    )


def test_valid_claim_manifest(sample_document, sample_image):
    manifest = ClaimManifest(
        claim_id="CLM-001",
        claimant_id="USR-001",
        document=sample_document,
        images=[sample_image],
    )

    assert manifest.claim_id == "CLM-001"
    assert len(manifest.images) == 1
    assert manifest.schema_version == "1.0"
    assert manifest.submitted_at.tzinfo is not None


def test_claim_requires_images(sample_document):
    with pytest.raises(ValidationError):
        ClaimManifest(
            claimant_id="USR-001",
            document=sample_document,
            images=[],
        )


def test_claim_rejects_duplicate_images(sample_document, sample_image):
    with pytest.raises(ValidationError):
        ClaimManifest(
            claimant_id="USR-001",
            document=sample_document,
            images=[sample_image, sample_image],
        )


def test_claim_rejects_non_pdf_document(sample_image):
    with pytest.raises(ValidationError):
        ClaimManifest(
            claimant_id="USR-001",
            document=sample_image,
            images=[sample_image],
        )


def test_claim_rejects_invalid_image(sample_document):
    invalid_image = S3ObjectReference(
        bucket="claims-test-bucket",
        key="damage.exe",
    )

    with pytest.raises(ValidationError):
        ClaimManifest(
            claimant_id="USR-001",
            document=sample_document,
            images=[invalid_image],
        )


def test_claim_manifest_json_roundtrip(sample_document, sample_image):
    manifest = ClaimManifest(
        claimant_id="USR-001",
        document=sample_document,
        images=[sample_image],
    )

    restored = ClaimManifest.model_validate_json(manifest.model_dump_json())

    assert restored == manifest


def test_document_accepts_missing_fields():
    result = DocumentResult(
        claim_id="CLM-001",
        status=ProcessingStatus.PARTIAL,
        missing_fields=["policy_number"],
    )

    assert result.fields.policy_number is None
    assert "policy_number" in result.missing_fields


def test_document_rejects_negative_claim_amount():
    with pytest.raises(ValidationError):
        NormalizedClaimFields(claimed_amount=-500)


def test_document_rejects_invalid_vehicle_year():
    with pytest.raises(ValidationError):
        NormalizedClaimFields(vehicle_year=1500)


def test_document_rejects_invalid_confidence():
    with pytest.raises(ValidationError):
        DocumentResult(
            claim_id="CLM-001",
            status=ProcessingStatus.SUCCESS,
            field_confidences={"policy_number": 1.5},
        )


def test_bounding_box_area():
    box = BoundingBox(
        x_min=0.1,
        y_min=0.2,
        x_max=0.5,
        y_max=0.6,
    )

    assert box.area == pytest.approx(0.16)


def test_bounding_box_rejects_reversed_coordinates():
    with pytest.raises(ValidationError):
        BoundingBox(
            x_min=0.8,
            y_min=0.2,
            x_max=0.3,
            y_max=0.6,
        )


def test_bounding_box_rejects_out_of_range():
    with pytest.raises(ValidationError):
        BoundingBox(
            x_min=-0.1,
            y_min=0.2,
            x_max=0.5,
            y_max=0.6,
        )


def test_vision_result_serialization(sample_image):
    result = VisionResult(
        claim_id="CLM-001",
        status=ProcessingStatus.SUCCESS,
        model_version="yolo-v1",
        images=[
            ImageAnalysisResult(
                image=sample_image,
                status=ProcessingStatus.SUCCESS,
                detections=[
                    DamageDetection(
                        damage_type=DamageType.DENT,
                        confidence=0.92,
                        bounding_box=BoundingBox(
                            x_min=0.1,
                            y_min=0.2,
                            x_max=0.5,
                            y_max=0.6,
                        ),
                    )
                ],
            )
        ],
    )

    payload = result.model_dump(mode="json")

    assert payload["status"] == "success"

    detection = payload["images"][0]["detections"][0]

    assert detection["damage_type"] == "dent"
    assert detection["confidence"] == 0.92

    restored = VisionResult.model_validate(payload)

    assert restored == result


def test_vision_accepts_no_damage(sample_image):
    result = ImageAnalysisResult(
        image=sample_image,
        status=ProcessingStatus.SUCCESS,
        detections=[],
    )

    assert result.detections == []
