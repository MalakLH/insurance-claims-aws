from datetime import UTC, datetime
from typing import Self

from pydantic import Field, model_validator

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
    NonEmptyString,
)
from src.contracts.enums import (
    DecisionReason,
    RoutingDecision,
)


class DecisionThresholds(ContractModel):
    max_fraud_score: ConfidenceScore = 0.30
    max_severity_score: ConfidenceScore = 0.40

    min_document_confidence: ConfidenceScore = 0.85
    min_vision_confidence: ConfidenceScore = 0.70


class ClaimDecision(ContractModel):
    schema_version: str = "1.0"

    claim_id: ClaimId

    decision: RoutingDecision

    reasons: list[DecisionReason] = Field(min_length=1)

    explanation: NonEmptyString

    fraud_score: ConfidenceScore | None = None
    severity_score: ConfidenceScore | None = None

    document_confidence: ConfidenceScore | None = None
    vision_confidence: ConfidenceScore | None = None

    thresholds: DecisionThresholds = Field(default_factory=DecisionThresholds)

    policy_version: NonEmptyString = "1.0"

    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.decision == RoutingDecision.FAST_TRACK:
            if set(self.reasons) != {DecisionReason.LOW_RISK}:
                raise ValueError(
                    "Fast-track decisions must have only the low-risk reason"
                )

            if any(
                value is None
                for value in (
                    self.fraud_score,
                    self.severity_score,
                    self.document_confidence,
                    self.vision_confidence,
                )
            ):
                raise ValueError("Fast-track requires complete scoring and confidence")

            if (
                self.fraud_score > self.thresholds.max_fraud_score
                or self.severity_score > self.thresholds.max_severity_score
                or self.document_confidence < self.thresholds.min_document_confidence
                or self.vision_confidence < self.thresholds.min_vision_confidence
            ):
                raise ValueError("Fast-track decision violates routing thresholds")

        elif DecisionReason.LOW_RISK in self.reasons:
            raise ValueError("Human review requires a review reason")

        return self
