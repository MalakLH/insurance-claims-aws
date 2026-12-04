from pydantic import Field

from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
)
from src.normalization.normalizer import NormalizationResult
from src.normalization.validator import REQUIRED_FIELDS


class DocumentConfidence(ContractModel):
    overall_confidence: ConfidenceScore

    mean_extracted_confidence: ConfidenceScore | None = None

    minimum_required_confidence: ConfidenceScore

    required_field_coverage: ConfidenceScore

    confidence_coverage: ConfidenceScore

    missing_confidence_fields: list[str] = Field(default_factory=list)


def calculate_document_confidence(
    normalized: NormalizationResult,
) -> DocumentConfidence:
    scores = []
    known_scores = []
    missing_confidence = []
    extracted_count = 0

    for field_name in REQUIRED_FIELDS:
        value = getattr(normalized.fields, field_name)

        if value is None:
            scores.append(0.0)
            continue

        extracted_count += 1

        confidence = normalized.field_confidences.get(field_name)

        if confidence is None:
            scores.append(0.0)
            missing_confidence.append(field_name)
            continue

        scores.append(confidence)
        known_scores.append(confidence)

    total_required = len(REQUIRED_FIELDS)

    return DocumentConfidence(
        overall_confidence=sum(scores) / total_required,
        mean_extracted_confidence=(
            sum(known_scores) / len(known_scores) if known_scores else None
        ),
        minimum_required_confidence=min(scores),
        required_field_coverage=(extracted_count / total_required),
        confidence_coverage=(len(known_scores) / total_required),
        missing_confidence_fields=missing_confidence,
    )
