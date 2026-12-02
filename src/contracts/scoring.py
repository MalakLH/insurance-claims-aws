from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
    NonEmptyString,
    S3ObjectReference,
)
from src.contracts.enums import ProcessingStatus, SeverityLevel

FiniteFloat = Annotated[
    float,
    Field(allow_inf_nan=False),
]


class FeatureContribution(ContractModel):
    feature_name: NonEmptyString
    contribution: FiniteFloat


class SeverityResult(ContractModel):
    score: ConfidenceScore
    level: SeverityLevel
    model_version: NonEmptyString

    method: Literal["heuristic", "ml"] = "heuristic"

    confidence: ConfidenceScore | None = None

    explanations: list[str] = Field(default_factory=list)


class FraudResult(ContractModel):
    score: ConfidenceScore
    model_version: NonEmptyString

    confidence: ConfidenceScore | None = None

    feature_contributions: list[FeatureContribution] = Field(default_factory=list)

    risk_factors: list[str] = Field(default_factory=list)


class ScoringResult(ContractModel):
    schema_version: str = "1.0"

    claim_id: ClaimId
    status: ProcessingStatus

    severity: SeverityResult | None = None
    fraud: FraudResult | None = None

    duplicate_image_detected: bool | None = None

    warnings: list[str] = Field(default_factory=list)

    raw_result: S3ObjectReference | None = None

    processing_time_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_successful_scoring(self) -> Self:
        if self.status == ProcessingStatus.SUCCESS:
            if self.severity is None or self.fraud is None:
                raise ValueError(
                    "Successful scoring requires severity and fraud results"
                )

        return self
