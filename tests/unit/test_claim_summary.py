import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.decision import ClaimDecision
from src.contracts.document import (
    DocumentResult,
    NormalizedClaimFields,
)
from src.contracts.enums import (
    DamageType,
    DecisionReason,
    ProcessingStatus,
    RoutingDecision,
)
from src.contracts.scoring import ScoringResult
from src.contracts.vision import (
    BoundingBox,
    DamageDetection,
    ImageAnalysisResult,
    VisionResult,
)
from src.genai.summary import (
    format_score,
    generate_claim_summary,
)

CLAIM_ID = "CLM-TEST-001"


@pytest.fixture
def decision():
    return ClaimDecision(
        claim_id=CLAIM_ID,
        decision=RoutingDecision.HUMAN_REVIEW,
        reasons=[DecisionReason.HIGH_FRAUD_RISK],
        explanation="Fraud score exceeds threshold.",
        fraud_score=0.80,
        severity_score=0.25,
        document_confidence=0.95,
        vision_confidence=0.90,
    )


@pytest.fixture
def document():
    return DocumentResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.SUCCESS,
        fields=NormalizedClaimFields(
            policy_number="POL-001",
            vehicle_make="Renault",
            vehicle_model="Clio",
            claimed_amount=500.0,
            currency="EUR",
            cause_of_loss="Parking collision",
        ),
        overall_confidence=0.95,
    )


def test_format_missing_score():
    assert format_score(None) == "Unavailable"


def test_format_zero_score():
    assert format_score(0.0) == "0.00"


def test_format_valid_score():
    assert format_score(0.856) == "0.86"


def test_summary_contains_claim_id(decision):
    summary = generate_claim_summary(decision)

    assert CLAIM_ID in summary


def test_summary_preserves_decision(decision):
    summary = generate_claim_summary(decision)

    assert "Decision: human_review" in summary
    assert "high fraud risk" in summary
    assert decision.explanation in summary


def test_summary_contains_document_fields(decision, document):
    summary = generate_claim_summary(
        decision,
        document=document,
    )

    assert "Renault Clio" in summary
    assert "POL-001" in summary
    assert "500.00 EUR" in summary
    assert "Parking collision" in summary


def test_missing_processing_results(decision):
    summary = generate_claim_summary(decision)

    assert "Document results unavailable" in summary
    assert "Vision results unavailable" in summary
    assert "Detailed scoring results unavailable" in summary


def test_summary_contains_scores(decision):
    summary = generate_claim_summary(decision)

    assert "Fraud risk score: 0.80" in summary
    assert "Severity score: 0.25" in summary


def test_summary_contains_warnings(decision, document):
    document.warnings = ["REPORTING_DATE_BEFORE_ACCIDENT"]
    document.missing_fields = ["accident_location"]

    summary = generate_claim_summary(
        decision,
        document=document,
    )

    assert "REPORTING_DATE_BEFORE_ACCIDENT" in summary
    assert "accident_location" in summary


def test_mismatched_claim_rejected(decision, document):
    document.claim_id = "OTHER-CLAIM"

    with pytest.raises(
        ValueError,
        match="different claim",
    ):
        generate_claim_summary(
            decision,
            document=document,
        )


def test_summary_is_deterministic(decision, document):
    first = generate_claim_summary(decision, document)
    second = generate_claim_summary(decision, document)

    assert first == second


def test_missing_currency_not_invented(decision, document):
    document.fields.currency = None

    summary = generate_claim_summary(decision, document)

    assert "currency unavailable" in summary
    assert "EUR" not in summary


@pytest.mark.parametrize(
    "duplicate,expected",
    [
        (True, "Detected"),
        (False, "Not detected"),
        (None, "Unavailable"),
    ],
)
def test_duplicate_image_summary(decision, duplicate, expected):
    scoring = ScoringResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.PARTIAL,
        duplicate_image_detected=duplicate,
    )

    summary = generate_claim_summary(
        decision,
        scoring=scoring,
    )

    assert f"Duplicate image check: {expected}" in summary


def test_summary_contains_damage_detections(decision):
    vision = VisionResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.SUCCESS,
        model_version="yolo-test-v1",
        overall_confidence=0.90,
        images=[
            ImageAnalysisResult(
                image=S3ObjectReference(
                    bucket="test-bucket",
                    key="images/damage.jpg",
                ),
                status=ProcessingStatus.SUCCESS,
                detections=[
                    DamageDetection(
                        damage_type=DamageType.DENT,
                        confidence=0.90,
                        bounding_box=BoundingBox(
                            x_min=0.1,
                            y_min=0.1,
                            x_max=0.4,
                            y_max=0.4,
                        ),
                    )
                ],
            )
        ],
    )

    summary = generate_claim_summary(
        decision,
        vision=vision,
    )

    assert "dent: 1 detection(s)" in summary
    assert "Vision confidence: 0.90" in summary
    assert "yolo-test-v1" in summary


def test_summary_without_damage_detections(decision):
    vision = VisionResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.PARTIAL,
        model_version="yolo-test-v1",
        warnings=["No reliable detections"],
    )

    summary = generate_claim_summary(
        decision,
        vision=vision,
    )

    assert "No damage detections returned" in summary
    assert "No reliable detections" in summary
