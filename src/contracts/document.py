from datetime import date
from typing import Annotated

from pydantic import Field

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
    S3ObjectReference,
)
from src.contracts.enums import ProcessingStatus

NonNegativeFloat = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]


class NormalizedClaimFields(ContractModel):
    external_claim_number: str | None = None

    policy_number: str | None = None
    claimant_name: str | None = None

    accident_date: date | None = None
    date_reported: date | None = None
    accident_location: str | None = None
    accident_description: str | None = None
    cause_of_loss: str | None = None

    vehicle_make: str | None = None
    vehicle_model: str | None = None

    vehicle_year: int | None = Field(
        default=None,
        ge=1900,
        le=2100,
    )

    vehicle_color: str | None = None
    registration_number: str | None = None

    claimed_amount: NonNegativeFloat | None = None
    currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
    )

    police_report_available: bool | None = None
    witness_available: bool | None = None
    injuries_reported: bool | None = None


class DocumentResult(ContractModel):
    schema_version: str = "1.0"

    claim_id: ClaimId
    status: ProcessingStatus

    fields: NormalizedClaimFields = Field(default_factory=NormalizedClaimFields)

    field_confidences: dict[str, ConfidenceScore] = Field(default_factory=dict)

    overall_confidence: ConfidenceScore | None = None

    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    raw_result: S3ObjectReference | None = None

    processing_time_ms: int = Field(default=0, ge=0)
