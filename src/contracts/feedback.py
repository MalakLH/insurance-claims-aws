from datetime import UTC, datetime
from typing import Annotated, Self
from uuid import uuid4

from pydantic import Field, model_validator

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
    NonEmptyString,
    S3ObjectReference,
)
from src.contracts.document import NormalizedClaimFields
from src.contracts.enums import ReviewOutcome
from src.contracts.vision import DamageDetection

NonNegativeAmount = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]


class ImageCorrection(ContractModel):
    image: S3ObjectReference

    corrected_detections: list[DamageDetection] = Field(default_factory=list)


class ReviewFeedback(ContractModel):
    schema_version: str = "1.0"

    feedback_id: str = Field(default_factory=lambda: str(uuid4()))

    claim_id: ClaimId
    reviewer_id: NonEmptyString

    outcome: ReviewOutcome

    corrected_fields: NormalizedClaimFields | None = None

    image_corrections: list[ImageCorrection] = Field(default_factory=list)

    confirmed_fraud: bool | None = None

    corrected_severity_score: ConfidenceScore | None = None

    approved_amount: NonNegativeAmount | None = None

    comments: NonEmptyString

    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def validate_review(self) -> Self:
        if self.outcome != ReviewOutcome.APPROVED:
            if self.approved_amount is not None:
                raise ValueError("Only approved claims may have an approved amount")

        return self
