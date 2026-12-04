from datetime import date
from time import perf_counter

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.contracts.enums import ProcessingStatus
from src.documents.confidence import (
    calculate_document_confidence,
)
from src.documents.textract_parser import (
    parse_textract_response,
)
from src.normalization.normalizer import (
    normalize_textract_result,
)
from src.normalization.validator import validate_claim


def process_document(
    claim_id: ClaimId,
    textract_responses: dict | list[dict],
    raw_result: S3ObjectReference | None = None,
    reference_date: date | None = None,
) -> DocumentResult:
    start_time = perf_counter()

    parsed = parse_textract_response(textract_responses)

    normalized = normalize_textract_result(parsed)

    validation = validate_claim(
        normalized,
        reference_date=reference_date,
    )

    confidence = calculate_document_confidence(normalized)

    warnings = list(normalized.warnings)

    for field_name in validation.missing_required_fields:
        warnings.append(f"MISSING_REQUIRED_FIELD: {field_name}")

    for issue in validation.issues:
        warnings.append(f"{issue.code}: {issue.message}")

    for field_name in confidence.missing_confidence_fields:
        warnings.append(f"MISSING_CONFIDENCE: {field_name}")

    extracted_count = sum(
        value is not None for value in normalized.fields.model_dump().values()
    )

    if extracted_count == 0:
        status = ProcessingStatus.FAILED

    elif not validation.is_valid or confidence.missing_confidence_fields:
        status = ProcessingStatus.PARTIAL

    else:
        status = ProcessingStatus.SUCCESS

    return DocumentResult(
        claim_id=claim_id,
        status=status,
        fields=normalized.fields,
        field_confidences=normalized.field_confidences,
        overall_confidence=confidence.overall_confidence,
        missing_fields=normalized.missing_fields,
        warnings=list(dict.fromkeys(warnings)),
        raw_result=raw_result,
        processing_time_ms=int((perf_counter() - start_time) * 1000),
    )
