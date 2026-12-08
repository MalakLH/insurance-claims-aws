from src.contracts.claim import ClaimId
from src.contracts.decision import ClaimDecision, DecisionThresholds
from src.contracts.document import DocumentResult
from src.contracts.enums import (
    DecisionReason,
    ProcessingStatus,
    RoutingDecision,
)
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.normalization.validator import REQUIRED_FIELDS

POLICY_VERSION = "1.0"

REASON_EXPLANATIONS = {
    DecisionReason.LOW_RISK: ("All required checks passed."),
    DecisionReason.HIGH_FRAUD_RISK: ("Fraud score exceeds the permitted threshold."),
    DecisionReason.HIGH_SEVERITY: ("Damage severity exceeds the permitted threshold."),
    DecisionReason.LOW_DOCUMENT_CONFIDENCE: (
        "Document extraction confidence is insufficient."
    ),
    DecisionReason.LOW_VISION_CONFIDENCE: (
        "Visual damage evidence is insufficient or uncertain."
    ),
    DecisionReason.MISSING_REQUIRED_FIELDS: ("Required claim information is missing."),
    DecisionReason.DUPLICATE_IMAGE: ("Potential duplicate image detected."),
    DecisionReason.PROCESSING_FAILURE: (
        "One or more processing stages did not complete successfully."
    ),
    DecisionReason.INCOMPLETE_SCORING: (
        "Required scoring or duplicate-check results are unavailable."
    ),
    DecisionReason.INCONSISTENT_INFORMATION: (
        "Processing warnings or inconsistencies require investigation."
    ),
}


class RoutingEngine:
    """Evaluate insurance claims using a deterministic routing policy."""

    def __init__(
        self,
        thresholds: DecisionThresholds | None = None,
    ):
        self.thresholds = thresholds if thresholds is not None else DecisionThresholds()

    def evaluate(
        self,
        claim_id: ClaimId,
        document: DocumentResult | None,
        vision: VisionResult | None,
        scoring: ScoringResult | None,
    ) -> ClaimDecision:
        reasons: list[DecisionReason] = []

        def add_reason(reason: DecisionReason) -> None:
            if reason not in reasons:
                reasons.append(reason)

        # Never combine results belonging to different claims.
        for result in (document, vision, scoring):
            if result is not None and result.claim_id != claim_id:
                raise ValueError("Processing result belongs to a different claim")

        document_confidence = (
            document.overall_confidence if document is not None else None
        )

        vision_confidence = vision.overall_confidence if vision is not None else None

        fraud_score = (
            scoring.fraud.score
            if scoring is not None and scoring.fraud is not None
            else None
        )

        severity_score = (
            scoring.severity.score
            if scoring is not None and scoring.severity is not None
            else None
        )

        # ------------------------------------------
        # 1. Document checks
        # ------------------------------------------

        if document is None:
            add_reason(DecisionReason.PROCESSING_FAILURE)
            add_reason(DecisionReason.MISSING_REQUIRED_FIELDS)

        else:
            if document.status != ProcessingStatus.SUCCESS:
                add_reason(DecisionReason.PROCESSING_FAILURE)

            for field_name in REQUIRED_FIELDS:
                value = getattr(document.fields, field_name)

                if (
                    value is None
                    or (isinstance(value, str) and not value.strip())
                    or field_name in document.missing_fields
                ):
                    add_reason(DecisionReason.MISSING_REQUIRED_FIELDS)

                confidence = document.field_confidences.get(field_name)

                if (
                    confidence is None
                    or confidence < self.thresholds.min_document_confidence
                ):
                    add_reason(DecisionReason.LOW_DOCUMENT_CONFIDENCE)

            if document.warnings:
                add_reason(DecisionReason.INCONSISTENT_INFORMATION)

        if (
            document_confidence is None
            or document_confidence < self.thresholds.min_document_confidence
        ):
            add_reason(DecisionReason.LOW_DOCUMENT_CONFIDENCE)

        # ------------------------------------------
        # 2. Vision checks
        # ------------------------------------------

        if vision is None:
            add_reason(DecisionReason.PROCESSING_FAILURE)

        else:
            if vision.status != ProcessingStatus.SUCCESS:
                add_reason(DecisionReason.PROCESSING_FAILURE)

            if not vision.images:
                add_reason(DecisionReason.LOW_VISION_CONFIDENCE)

            if not any(image.detections for image in vision.images):
                add_reason(DecisionReason.LOW_VISION_CONFIDENCE)

            for image in vision.images:
                if image.status != ProcessingStatus.SUCCESS:
                    add_reason(DecisionReason.PROCESSING_FAILURE)

                if image.warnings:
                    add_reason(DecisionReason.INCONSISTENT_INFORMATION)

            if vision.warnings:
                add_reason(DecisionReason.INCONSISTENT_INFORMATION)

        if (
            vision_confidence is None
            or vision_confidence < self.thresholds.min_vision_confidence
        ):
            add_reason(DecisionReason.LOW_VISION_CONFIDENCE)

        # ------------------------------------------
        # 3. Scoring checks
        # ------------------------------------------

        if scoring is None:
            add_reason(DecisionReason.PROCESSING_FAILURE)
            add_reason(DecisionReason.INCOMPLETE_SCORING)

        else:
            if scoring.status != ProcessingStatus.SUCCESS:
                add_reason(DecisionReason.PROCESSING_FAILURE)

            if scoring.duplicate_image_detected is True:
                add_reason(DecisionReason.DUPLICATE_IMAGE)

            elif scoring.duplicate_image_detected is None:
                add_reason(DecisionReason.INCOMPLETE_SCORING)

            if scoring.warnings:
                add_reason(DecisionReason.INCONSISTENT_INFORMATION)

        if fraud_score is None:
            add_reason(DecisionReason.INCOMPLETE_SCORING)

        elif fraud_score > self.thresholds.max_fraud_score:
            add_reason(DecisionReason.HIGH_FRAUD_RISK)

        if severity_score is None:
            add_reason(DecisionReason.INCOMPLETE_SCORING)

        elif severity_score > self.thresholds.max_severity_score:
            add_reason(DecisionReason.HIGH_SEVERITY)

        # ------------------------------------------
        # 4. Final routing decision
        # ------------------------------------------

        if reasons:
            decision = RoutingDecision.HUMAN_REVIEW

        else:
            decision = RoutingDecision.FAST_TRACK
            reasons = [DecisionReason.LOW_RISK]

        explanation = " ".join(REASON_EXPLANATIONS[reason] for reason in reasons)

        return ClaimDecision(
            claim_id=claim_id,
            decision=decision,
            reasons=reasons,
            explanation=explanation,
            fraud_score=fraud_score,
            severity_score=severity_score,
            document_confidence=document_confidence,
            vision_confidence=vision_confidence,
            thresholds=self.thresholds.model_copy(deep=True),
            policy_version=POLICY_VERSION,
        )
