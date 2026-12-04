import re
from collections import defaultdict
from datetime import date, datetime
from typing import Literal

from pydantic import Field, ValidationError

from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
)
from src.contracts.document import NormalizedClaimFields
from src.documents.textract_parser import (
    ExtractedField,
    ParsedTextractResult,
)
from src.normalization.field_mapping import (
    resolve_field_name,
)

NormalizedValue = str | int | float | bool | date

DATE_FIELDS = {
    "accident_date",
    "date_reported",
}

BOOLEAN_FIELDS = {
    "police_report_available",
    "witness_available",
    "injuries_reported",
}

EMPTY_VALUES = {
    "",
    "n/a",
    "not available",
    "not provided",
    "unknown",
    "none",
    "null",
    "-",
    "--",
}


class NormalizationResult(ContractModel):
    fields: NormalizedClaimFields = Field(
        default_factory=NormalizedClaimFields
    )

    field_confidences: dict[
        str, ConfidenceScore
    ] = Field(default_factory=dict)

    selected_sources: dict[
        str, Literal["form", "query"]
    ] = Field(default_factory=dict)

    missing_fields: list[str] = Field(
        default_factory=list
    )

    conflicting_fields: list[str] = Field(
        default_factory=list
    )

    invalid_fields: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

def normalize_date(value: str) -> date:
    formats = (
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d %B %Y",
        "%d %b %Y",
    )

    for date_format in formats:
        try:
            return datetime.strptime(
                value,
                date_format,
            ).date()
        except ValueError:
            continue

    raise ValueError("Unsupported or invalid date")

def normalize_amount(value: str) -> float:
    value = value.strip()

    pattern = (
        r"(?:[0-9]+|[0-9]{1,3}"
        r"(?:,[0-9]{3})+)"
        r"(?:\.[0-9]{1,2})?"
    )

    if not re.fullmatch(pattern, value):
        raise ValueError("Invalid monetary amount")

    return float(value.replace(",", ""))

def normalize_boolean(value: str) -> bool:
    normalized = value.strip().casefold()

    if normalized in {"yes", "true", "y"}:
        return True

    if normalized in {"no", "false", "n"}:
        return False

    raise ValueError("Invalid boolean value")

def normalize_field_value(
    field_name: str,
    raw_value: str,
) -> NormalizedValue | None:
    value = " ".join(raw_value.split())

    if value.casefold() in EMPTY_VALUES:
        return None

    if field_name in DATE_FIELDS:
        return normalize_date(value)

    if field_name in BOOLEAN_FIELDS:
        return normalize_boolean(value)

    if field_name == "claimed_amount":
        return normalize_amount(value)

    if field_name == "vehicle_year":
        if not re.fullmatch(r"[0-9]{4}", value):
            raise ValueError("Invalid vehicle year")

        return int(value)

    if field_name == "currency":
        value = value.upper()

        if not re.fullmatch(r"[A-Z]{3}", value):
            raise ValueError("Invalid currency code")

        return value

    return value

def candidate_priority(
    candidate: ExtractedField,
) -> tuple[float, int]:
    confidence = (
        candidate.confidence
        if candidate.confidence is not None
        else -1.0
    )

    source_priority = (
        1 if candidate.source == "query" else 0
    )

    return confidence, source_priority

def normalize_textract_result(
    parsed: ParsedTextractResult,
) -> NormalizationResult:
    grouped: dict[
        str, list[ExtractedField]
    ] = defaultdict(list)

    warnings = list(parsed.warnings)

    for candidate in parsed.all_fields:
        if candidate.source == "query":
            field_name = (
                candidate.field_name
                if candidate.field_name
                in NormalizedClaimFields.model_fields
                else None
            )
        else:
            field_name = resolve_field_name(
                candidate.field_name
            )

        if field_name is None:
            warnings.append(
                f"Unmapped field: {candidate.field_name}"
            )
            continue

        grouped[field_name].append(candidate)

    values = {}
    confidences = {}
    sources = {}

    conflicting_fields = []
    invalid_fields = []

    for field_name, candidates in grouped.items():
        valid_candidates = []

        for candidate in candidates:
            try:
                normalized = normalize_field_value(
                    field_name,
                    candidate.value,
                )

                if normalized is None:
                    continue

                validated = (
                    NormalizedClaimFields.model_validate(
                        {field_name: normalized}
                    )
                )

                normalized = getattr(
                    validated,
                    field_name,
                )

            except (ValueError, ValidationError):
                invalid_fields.append(field_name)

                warnings.append(
                    f"Invalid value for {field_name} "
                    f"from {candidate.source}"
                )
                continue

            valid_candidates.append(
                (candidate, normalized)
            )

        if not valid_candidates:
            continue

        distinct_values = {
            normalized
            for _, normalized in valid_candidates
        }

        if len(distinct_values) > 1:
            conflicting_fields.append(field_name)

            warnings.append(
                f"Conflicting values for {field_name}"
            )

        selected, normalized = max(
            valid_candidates,
            key=lambda item: candidate_priority(
                item[0]
            ),
        )

        values[field_name] = normalized
        sources[field_name] = selected.source

        if selected.confidence is not None:
            confidences[field_name] = (
                selected.confidence
            )

    fields = NormalizedClaimFields.model_validate(
        values
    )

    missing_fields = [
        field_name
        for field_name, value
        in fields.model_dump().items()
        if value is None
    ]

    return NormalizationResult(
        fields=fields,
        field_confidences=confidences,
        selected_sources=sources,
        missing_fields=missing_fields,
        conflicting_fields=sorted(
            set(conflicting_fields)
        ),
        invalid_fields=sorted(
            set(invalid_fields)
        ),
        warnings=list(dict.fromkeys(warnings)),
    )