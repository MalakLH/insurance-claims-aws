import pytest
from pydantic import TypeAdapter, ValidationError

from src.contracts.claim import ClaimManifest
from src.contracts.common import (
    ConfidenceScore,
    S3ObjectReference,
)
from src.contracts.decision import (
    ClaimDecision,
    DecisionThresholds,
)
from src.contracts.document import (
    DocumentResult,
    NormalizedClaimFields,
)
from src.contracts.enums import (
    ClaimStatus,
    DamageType,
    DecisionReason,
    ProcessingStatus,
    ReviewOutcome,
    RoutingDecision,
    SeverityLevel,
)
from src.contracts.feedback import (
    ImageCorrection,
    ReviewFeedback,
)
from src.contracts.scoring import (
    FeatureContribution,
    FraudResult,
    ScoringResult,
    SeverityResult,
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


@pytest.mark.parametrize(
    "extension",
    [".docx", ".txt", ".csv", ".exe", ".zip", ""],
)
def test_claim_rejects_unsupported_document(
    sample_image,
    extension,
):
    document = S3ObjectReference(
        bucket="claims-bucket",
        key=f"claims/CLM-001/documents/claim{extension}",
    )

    with pytest.raises(
        ValidationError,
        match="Claim document must be",
    ):
        ClaimManifest(
            claimant_id="USER-001",
            document=document,
            images=[sample_image],
        )


@pytest.mark.parametrize(
    "extension",
    [
        ".pdf",
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".PDF",
        ".JPG",
        ".JPEG",
        ".PNG",
        ".TIF",
        ".TIFF",
    ],
)
def test_claim_accepts_supported_document_formats(
    sample_image,
    extension,
):
    document = S3ObjectReference(
        bucket="claims-bucket",
        key=f"claims/CLM-001/documents/claim{extension}",
    )

    manifest = ClaimManifest(
        claimant_id="USER-001",
        document=document,
        images=[sample_image],
    )

    assert manifest.document == document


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


def test_document_accepts_extended_fields():
    fields = NormalizedClaimFields(
        external_claim_number="EXT-001",
        policy_number="POL-001",
        claimant_name="Alex Morgan",
        accident_date="2026-11-25",
        date_reported="2026-11-27",
        cause_of_loss="Rear-end collision",
        vehicle_make="Toyota",
        vehicle_model="Corolla",
        vehicle_year=2021,
        vehicle_color="Silver",
        injuries_reported=False,
    )

    assert fields.external_claim_number == "EXT-001"
    assert fields.date_reported.isoformat() == "2026-11-27"
    assert fields.cause_of_loss == "Rear-end collision"
    assert fields.vehicle_color == "Silver"
    assert fields.injuries_reported is False


def test_extended_document_fields_are_optional():
    fields = NormalizedClaimFields()

    assert fields.external_claim_number is None
    assert fields.date_reported is None
    assert fields.cause_of_loss is None
    assert fields.vehicle_color is None
    assert fields.injuries_reported is None


def test_document_rejects_invalid_reporting_date():
    with pytest.raises(ValidationError):
        NormalizedClaimFields(
            date_reported="not-a-date",
        )


def test_document_preserves_inconsistent_dates():
    fields = NormalizedClaimFields(
        accident_date="2026-11-25",
        date_reported="2026-11-20",
    )

    assert fields.date_reported < fields.accident_date


def test_extended_document_fields_json_roundtrip():
    fields = NormalizedClaimFields(
        external_claim_number="EXT-001",
        date_reported="2026-11-27",
        cause_of_loss="Hail damage",
        vehicle_color="Blue",
        injuries_reported=True,
    )

    restored = NormalizedClaimFields.model_validate_json(fields.model_dump_json())

    assert restored == fields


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


def test_bounding_box_rejects_reversed_vertical_coordinates():
    with pytest.raises(ValidationError):
        BoundingBox(
            x_min=0.1,
            y_min=0.8,
            x_max=0.5,
            y_max=0.3,
        )


@pytest.fixture
def sample_severity():
    return SeverityResult(
        score=0.25,
        level=SeverityLevel.LOW,
        model_version="severity-v1",
        method="heuristic",
    )


@pytest.fixture
def sample_fraud():
    return FraudResult(
        score=0.15,
        model_version="fraud-v1",
        feature_contributions=[
            FeatureContribution(
                feature_name="claim_amount",
                contribution=0.42,
            )
        ],
    )


def test_valid_scoring_result(sample_severity, sample_fraud):
    result = ScoringResult(
        claim_id="CLM-001",
        status=ProcessingStatus.SUCCESS,
        severity=sample_severity,
        fraud=sample_fraud,
        duplicate_image_detected=False,
    )

    assert result.severity.score == 0.25
    assert result.fraud.score == 0.15


def test_scoring_rejects_incomplete_success(sample_severity):
    with pytest.raises(ValidationError):
        ScoringResult(
            claim_id="CLM-001",
            status=ProcessingStatus.SUCCESS,
            severity=sample_severity,
        )


def test_scoring_accepts_partial_result(sample_severity):
    result = ScoringResult(
        claim_id="CLM-001",
        status=ProcessingStatus.PARTIAL,
        severity=sample_severity,
    )

    assert result.fraud is None


def test_fraud_rejects_invalid_score():
    with pytest.raises(ValidationError):
        FraudResult(
            score=1.5,
            model_version="fraud-v1",
        )


def test_severity_rejects_invalid_score():
    with pytest.raises(ValidationError):
        SeverityResult(
            score=-0.1,
            level=SeverityLevel.LOW,
            model_version="severity-v1",
        )


def test_feature_contribution_accepts_negative_values():
    contribution = FeatureContribution(
        feature_name="policy_age",
        contribution=-2.5,
    )

    assert contribution.contribution == -2.5


def test_feature_contribution_rejects_infinity():
    with pytest.raises(ValidationError):
        FeatureContribution(
            feature_name="claim_amount",
            contribution=float("inf"),
        )


def test_scoring_json_roundtrip(sample_severity, sample_fraud):
    result = ScoringResult(
        claim_id="CLM-001",
        status=ProcessingStatus.SUCCESS,
        severity=sample_severity,
        fraud=sample_fraud,
    )

    restored = ScoringResult.model_validate_json(result.model_dump_json())

    assert restored == result


@pytest.fixture
def fast_track_payload():
    return {
        "claim_id": "CLM-001",
        "decision": RoutingDecision.FAST_TRACK,
        "reasons": [DecisionReason.LOW_RISK],
        "explanation": "All routing conditions satisfied",
        "fraud_score": 0.15,
        "severity_score": 0.25,
        "document_confidence": 0.95,
        "vision_confidence": 0.88,
    }


def test_valid_fast_track_decision(fast_track_payload):
    result = ClaimDecision(**fast_track_payload)

    assert result.decision == RoutingDecision.FAST_TRACK
    assert result.decided_at.tzinfo is not None


def test_fast_track_rejects_review_reason(fast_track_payload):
    fast_track_payload["reasons"] = [DecisionReason.HIGH_FRAUD_RISK]

    with pytest.raises(ValidationError):
        ClaimDecision(**fast_track_payload)


@pytest.mark.parametrize(
    "field",
    [
        "fraud_score",
        "severity_score",
        "document_confidence",
        "vision_confidence",
    ],
)
def test_fast_track_requires_complete_scores(fast_track_payload, field):
    fast_track_payload[field] = None

    with pytest.raises(ValidationError):
        ClaimDecision(**fast_track_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fraud_score", 0.90),
        ("severity_score", 0.80),
        ("document_confidence", 0.50),
        ("vision_confidence", 0.40),
    ],
)
def test_fast_track_rejects_threshold_violations(fast_track_payload, field, value):
    fast_track_payload[field] = value

    with pytest.raises(ValidationError):
        ClaimDecision(**fast_track_payload)


def test_fast_track_accepts_threshold_boundaries(
    fast_track_payload,
):
    fast_track_payload.update(
        fraud_score=0.30,
        severity_score=0.40,
        document_confidence=0.85,
        vision_confidence=0.70,
    )

    result = ClaimDecision(**fast_track_payload)

    assert result.decision == RoutingDecision.FAST_TRACK


def test_valid_human_review_decision():
    result = ClaimDecision(
        claim_id="CLM-001",
        decision=RoutingDecision.HUMAN_REVIEW,
        reasons=[DecisionReason.HIGH_FRAUD_RISK],
        explanation="Fraud score exceeds threshold",
        fraud_score=0.92,
    )

    assert result.decision == RoutingDecision.HUMAN_REVIEW


def test_human_review_rejects_low_risk_reason():
    with pytest.raises(ValidationError):
        ClaimDecision(
            claim_id="CLM-001",
            decision=RoutingDecision.HUMAN_REVIEW,
            reasons=[DecisionReason.LOW_RISK],
            explanation="Invalid reason",
        )


def test_decision_requires_reasons():
    with pytest.raises(ValidationError):
        ClaimDecision(
            claim_id="CLM-001",
            decision=RoutingDecision.HUMAN_REVIEW,
            reasons=[],
            explanation="Missing reasons",
        )


def test_invalid_routing_threshold():
    with pytest.raises(ValidationError):
        DecisionThresholds(max_fraud_score=1.5)


def test_valid_review_feedback():
    feedback = ReviewFeedback(
        claim_id="CLM-001",
        reviewer_id="ADJ-001",
        outcome=ReviewOutcome.APPROVED,
        approved_amount=1500.0,
        confirmed_fraud=False,
        comments="Claim verified",
    )

    assert feedback.approved_amount == 1500.0
    assert feedback.confirmed_fraud is False


def test_rejected_claim_does_not_imply_fraud():
    feedback = ReviewFeedback(
        claim_id="CLM-001",
        reviewer_id="ADJ-001",
        outcome=ReviewOutcome.REJECTED,
        comments="Insufficient supporting evidence",
    )

    assert feedback.confirmed_fraud is None


def test_feedback_rejects_negative_amount():
    with pytest.raises(ValidationError):
        ReviewFeedback(
            claim_id="CLM-001",
            reviewer_id="ADJ-001",
            outcome=ReviewOutcome.APPROVED,
            approved_amount=-500,
            comments="Invalid amount",
        )


def test_rejected_claim_cannot_have_approved_amount():
    with pytest.raises(ValidationError):
        ReviewFeedback(
            claim_id="CLM-001",
            reviewer_id="ADJ-001",
            outcome=ReviewOutcome.REJECTED,
            approved_amount=500,
            comments="Invalid review",
        )


def test_feedback_requires_comments():
    with pytest.raises(ValidationError):
        ReviewFeedback(
            claim_id="CLM-001",
            reviewer_id="ADJ-001",
            outcome=ReviewOutcome.APPROVED,
            comments="",
        )


def test_feedback_accepts_corrected_document():
    feedback = ReviewFeedback(
        claim_id="CLM-001",
        reviewer_id="ADJ-001",
        outcome=ReviewOutcome.APPROVED,
        corrected_fields=NormalizedClaimFields(policy_number="POL-002"),
        comments="Corrected policy number",
    )

    assert feedback.corrected_fields.policy_number == "POL-002"


def test_feedback_accepts_image_correction(sample_image):
    correction = ImageCorrection(
        image=sample_image,
        corrected_detections=[],
    )

    feedback = ReviewFeedback(
        claim_id="CLM-001",
        reviewer_id="ADJ-001",
        outcome=ReviewOutcome.APPROVED,
        image_corrections=[correction],
        comments="Removed false positive detection",
    )

    assert len(feedback.image_corrections) == 1


def test_feedback_json_roundtrip():
    feedback = ReviewFeedback(
        claim_id="CLM-001",
        reviewer_id="ADJ-001",
        outcome=ReviewOutcome.NEEDS_INFORMATION,
        comments="Additional photographs required",
    )

    restored = ReviewFeedback.model_validate_json(feedback.model_dump_json())

    assert restored == feedback
