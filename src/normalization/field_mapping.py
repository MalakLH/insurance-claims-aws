import re
from typing import Final

from src.contracts.document import NormalizedClaimFields

FORM_FIELD_MAPPING: Final[dict[str, str]] = {
    "claim number": "external_claim_number",
    "policy number": "policy_number",
    "claimant name": "claimant_name",
    "vehicle make": "vehicle_make",
    "vehicle model": "vehicle_model",
    "manufacturing year": "vehicle_year",
    "vehicle color": "vehicle_color",
    "registration number": "registration_number",
    "date of loss": "accident_date",
    "date reported": "date_reported",
    "accident location": "accident_location",
    "cause of loss": "cause_of_loss",
    "description of loss": "accident_description",
    "claimed amount": "claimed_amount",
    "currency": "currency",
    "police report available": "police_report_available",
    "witness available": "witness_available",
    "injuries reported": "injuries_reported",
}

FIELD_ALIASES: Final[dict[str, str]] = {
    "claim no": "external_claim_number",
    "policy no": "policy_number",
    "insured name": "claimant_name",
    "vehicle year": "vehicle_year",
    "vehicle registration number": "registration_number",
    "vehicle colour": "vehicle_color",
    "accident date": "accident_date",
    "reporting date": "date_reported",
    "accident description": "accident_description",
    "amount claimed": "claimed_amount",
}


def normalize_label(label: str) -> str:
    label = label.casefold().strip()
    label = re.sub(r"[^a-z0-9\s]", " ", label)

    return " ".join(label.split())


def resolve_field_name(label: str) -> str | None:
    if label in NormalizedClaimFields.model_fields:
        return label

    normalized = normalize_label(label)

    return (
        FORM_FIELD_MAPPING.get(normalized)
        or FIELD_ALIASES.get(normalized)
    )