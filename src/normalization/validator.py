from datetime import date
from typing import Final, Literal

from pydantic import Field

from src.contracts.common import ContractModel
from src.normalization.normalizer import NormalizationResult

REQUIRED_FIELDS: Final[tuple[str, ...]] = (
    "policy_number",
    "claimant_name",
    "accident_date",
    "date_reported",
    "accident_location",
    "accident_description",
    "cause_of_loss",
    "vehicle_make",
    "vehicle_model",
    "vehicle_year",
    "registration_number",
    "claimed_amount",
    "currency",
)

IssueSeverity = Literal["error", "warning"]


class ValidationIssue(ContractModel):
    code: str
    message: str
    fields: list[str] = Field(default_factory=list)
    severity: IssueSeverity = "error"


class ClaimValidationResult(ContractModel):
    missing_required_fields: list[str] = Field(default_factory=list)

    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.missing_required_fields and not any(
            issue.severity == "error" for issue in self.issues
        )


def validate_claim(
    normalized: NormalizationResult,
    reference_date: date | None = None,
) -> ClaimValidationResult:
    reference_date = reference_date or date.today()

    fields = normalized.fields
    issues = []

    missing_required = [
        field_name
        for field_name in REQUIRED_FIELDS
        if getattr(fields, field_name) is None
    ]

    if (
        fields.accident_date is not None
        and fields.date_reported is not None
        and fields.date_reported < fields.accident_date
    ):
        issues.append(
            ValidationIssue(
                code="REPORTING_DATE_BEFORE_ACCIDENT",
                message="Claim reported before the accident occurred",
                fields=["accident_date", "date_reported"],
            )
        )

    if fields.accident_date is not None and fields.accident_date > reference_date:
        issues.append(
            ValidationIssue(
                code="FUTURE_ACCIDENT_DATE",
                message="Accident date is in the future",
                fields=["accident_date"],
            )
        )

    if fields.date_reported is not None and fields.date_reported > reference_date:
        issues.append(
            ValidationIssue(
                code="FUTURE_REPORTING_DATE",
                message="Reporting date is in the future",
                fields=["date_reported"],
            )
        )

    if (
        fields.vehicle_year is not None
        and fields.accident_date is not None
        and fields.vehicle_year > fields.accident_date.year
    ):
        issues.append(
            ValidationIssue(
                code="VEHICLE_YEAR_AFTER_ACCIDENT",
                message="Manufacturing year is after the accident",
                fields=["vehicle_year", "accident_date"],
            )
        )

    for field_name in normalized.conflicting_fields:
        issues.append(
            ValidationIssue(
                code="CONFLICTING_EXTRACTION",
                message=f"Conflicting candidates for {field_name}",
                fields=[field_name],
            )
        )

    for field_name in normalized.invalid_fields:
        issues.append(
            ValidationIssue(
                code="INVALID_EXTRACTION",
                message=f"Invalid candidate for {field_name}",
                fields=[field_name],
            )
        )

    for warning in normalized.warnings:
        if (
            warning == "Textract returned PARTIAL_SUCCESS"
            or warning == "Textract response pagination is incomplete"
            or warning.startswith("Missing VALUE block:")
            or warning.startswith("Missing ANSWER block:")
            or warning.startswith("Invalid ANSWER block:")
            or warning.startswith("Textract warning:")
            or warning == "Encountered QUERY block without alias"
        ):
            issues.append(
                ValidationIssue(
                    code="INCOMPLETE_EXTRACTION",
                    message=warning,
                )
            )

    return ClaimValidationResult(
        missing_required_fields=missing_required,
        issues=issues,
    )
