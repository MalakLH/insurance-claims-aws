from datetime import date

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.decision import DecisionThresholds
from src.contracts.document import (
    DocumentResult,
    NormalizedClaimFields,
)
from src.contracts.enums import (
    DamageType,
    DecisionReason,
    ProcessingStatus,
    RoutingDecision,
    SeverityLevel,
)
from src.contracts.scoring import (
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
from src.normalization.validator import REQUIRED_FIELDS
from src.routing.engine import RoutingEngine

CLAIM_ID = "CLM-TEST-001"


@pytest.fixture
def engine():
    return RoutingEngine()


@pytest.fixture
def document():
    return DocumentResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.SUCCESS,
        fields=NormalizedClaimFields(
            policy_number="POL-001",
            claimant_name="Test Customer",
            accident_date=date(2026, 11, 1),
            date_reported=date(2026, 11, 2),
            accident_location="Test Street",
            accident_description="Minor parking collision",
            cause_of_loss="Parking collision",
            vehicle_make="Renault",
            vehicle_model="Clio",
            vehicle_year=2021,
            registration_number="TEST-001",
            claimed_amount=500.0,
            currency="EUR",
        ),
        field_confidences={field: 0.95 for field in REQUIRED_FIELDS},
        overall_confidence=0.95,
    )


@pytest.fixture
def vision():
    return VisionResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.SUCCESS,
        model_version="yolo-test-v1",
        overall_confidence=0.90,
        images=[
            ImageAnalysisResult(
                image=S3ObjectReference(
                    bucket="test-bucket",
                    key="claims/test/images/damage.jpg",
                ),
                status=ProcessingStatus.SUCCESS,
                detections=[
                    DamageDetection(
                        damage_type=DamageType.DENT,
                        confidence=0.90,
                        bounding_box=BoundingBox(
                            x_min=0.1,
                            y_min=0.1,
                            x_max=0.3,
                            y_max=0.3,
                        ),
                    )
                ],
            )
        ],
    )


@pytest.fixture
def scoring():
    return ScoringResult(
        claim_id=CLAIM_ID,
        status=ProcessingStatus.SUCCESS,
        severity=SeverityResult(
            score=0.20,
            level=SeverityLevel.LOW,
            model_version="severity-test-v1",
        ),
        fraud=FraudResult(
            score=0.10,
            model_version="fraud-test-v1",
        ),
        duplicate_image_detected=False,
    )


def test_low_risk_claim(engine, document, vision, scoring):
    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.FAST_TRACK
    assert result.reasons == [DecisionReason.LOW_RISK]


def test_high_fraud_risk(engine, document, vision, scoring):
    scoring.fraud.score = 0.80

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.HIGH_FRAUD_RISK in result.reasons


def test_high_severity(engine, document, vision, scoring):
    scoring.severity.score = 0.90
    scoring.severity.level = SeverityLevel.CRITICAL

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.HIGH_SEVERITY in result.reasons


def test_low_document_confidence(engine, document, vision, scoring):
    document.overall_confidence = 0.50

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.LOW_DOCUMENT_CONFIDENCE in result.reasons


def test_low_individual_field_confidence(engine, document, vision, scoring):
    document.field_confidences["policy_number"] = 0.40

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.LOW_DOCUMENT_CONFIDENCE in result.reasons


def test_missing_field_confidence(engine, document, vision, scoring):
    document.field_confidences.pop("policy_number")

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.LOW_DOCUMENT_CONFIDENCE in result.reasons


def test_low_vision_confidence(engine, document, vision, scoring):
    vision.overall_confidence = 0.30

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.LOW_VISION_CONFIDENCE in result.reasons


def test_missing_required_field(engine, document, vision, scoring):
    document.fields.policy_number = None

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.MISSING_REQUIRED_FIELDS in result.reasons


@pytest.mark.parametrize("duplicate", [True, None])
def test_duplicate_image_check(engine, document, vision, scoring, duplicate):
    scoring.duplicate_image_detected = duplicate

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    expected_reason = (
        DecisionReason.DUPLICATE_IMAGE
        if duplicate is True
        else DecisionReason.INCOMPLETE_SCORING
    )

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert expected_reason in result.reasons


@pytest.mark.parametrize("stage", ["document", "vision", "scoring"])
@pytest.mark.parametrize(
    "status",
    [ProcessingStatus.FAILED, ProcessingStatus.PARTIAL],
)
def test_unsuccessful_processing(engine, document, vision, scoring, stage, status):
    results = {
        "document": document,
        "vision": vision,
        "scoring": scoring,
    }

    results[stage].status = status

    result = engine.evaluate(CLAIM_ID, **results)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.PROCESSING_FAILURE in result.reasons


@pytest.mark.parametrize("stage", ["document", "vision", "scoring"])
def test_missing_processing_result(engine, document, vision, scoring, stage):
    results = {
        "document": document,
        "vision": vision,
        "scoring": scoring,
    }

    results[stage] = None

    result = engine.evaluate(CLAIM_ID, **results)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.PROCESSING_FAILURE in result.reasons


def test_all_results_missing(engine):
    result = engine.evaluate(CLAIM_ID, None, None, None)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert result.fraud_score is None
    assert result.severity_score is None


def test_document_warnings(engine, document, vision, scoring):
    document.warnings = ["REPORTING_DATE_BEFORE_ACCIDENT"]

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.INCONSISTENT_INFORMATION in result.reasons


def test_no_damage_detected(engine, document, vision, scoring):
    vision.images[0].detections = []

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.LOW_VISION_CONFIDENCE in result.reasons


def test_failed_image_processing(engine, document, vision, scoring):
    vision.images[0].status = ProcessingStatus.FAILED

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.PROCESSING_FAILURE in result.reasons


def test_multiple_risk_factors(engine, document, vision, scoring):
    scoring.fraud.score = 0.80
    scoring.severity.score = 0.90
    scoring.duplicate_image_detected = True
    document.overall_confidence = 0.50

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW

    assert set(result.reasons) == {
        DecisionReason.HIGH_FRAUD_RISK,
        DecisionReason.HIGH_SEVERITY,
        DecisionReason.DUPLICATE_IMAGE,
        DecisionReason.LOW_DOCUMENT_CONFIDENCE,
    }

    assert len(result.reasons) == 4


def test_exact_threshold_boundaries(engine, document, vision, scoring):
    document.overall_confidence = 0.85

    document.field_confidences = {field: 0.85 for field in REQUIRED_FIELDS}

    vision.overall_confidence = 0.70
    scoring.fraud.score = 0.30
    scoring.severity.score = 0.40

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.FAST_TRACK


def test_custom_thresholds(document, vision, scoring):
    engine = RoutingEngine(
        thresholds=DecisionThresholds(
            max_fraud_score=0.05,
        )
    )

    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    assert result.decision == RoutingDecision.HUMAN_REVIEW
    assert DecisionReason.HIGH_FRAUD_RISK in result.reasons


def test_mismatched_claim_id(engine, document, vision, scoring):
    vision.claim_id = "OTHER-CLAIM"

    with pytest.raises(
        ValueError,
        match="different claim",
    ):
        engine.evaluate(CLAIM_ID, document, vision, scoring)


def test_decision_serialization(engine, document, vision, scoring):
    result = engine.evaluate(CLAIM_ID, document, vision, scoring)

    payload = result.model_dump(mode="json")

    assert payload["decision"] == "fast_track"
    assert payload["reasons"] == ["low_risk"]
    assert payload["policy_version"] == "1.0"
    assert payload["fraud_score"] == 0.10
    assert payload["severity_score"] == 0.20
    assert payload["explanation"]
    assert payload["decided_at"]
