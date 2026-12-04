from datetime import date

import pytest

from src.contracts.enums import ProcessingStatus
from src.documents.processor import process_document
from src.documents.synthetic_data import generate_claim
from src.normalization.validator import REQUIRED_FIELDS
from tests.fixtures.textract_factory import (
    build_synthetic_textract_response,
)

pytestmark = pytest.mark.integration

REFERENCE_DATE = date(2026, 11, 30)


def test_complete_document_pipeline():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    response = build_synthetic_textract_response(claim)

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.status == ProcessingStatus.SUCCESS
    assert result.fields == claim.fields
    assert result.missing_fields == []
    assert result.warnings == []

    assert result.overall_confidence == pytest.approx(0.98)


def test_incomplete_document_pipeline():
    claim = generate_claim(
        index=2,
        seed=42,
        scenario="incomplete",
    )

    response = build_synthetic_textract_response(claim)

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    missing_required = set(claim.intentionally_missing_fields).intersection(
        REQUIRED_FIELDS
    )

    expected_status = (
        ProcessingStatus.PARTIAL if missing_required else ProcessingStatus.SUCCESS
    )

    assert result.status == expected_status
    assert result.fields == claim.fields

    assert set(result.missing_fields) == set(claim.intentionally_missing_fields)

    for field_name in missing_required:
        assert f"MISSING_REQUIRED_FIELD: {field_name}" in result.warnings


def test_inconsistent_document_pipeline():
    claim = generate_claim(
        index=3,
        seed=42,
        scenario="inconsistent",
    )

    response = build_synthetic_textract_response(claim)

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.status == ProcessingStatus.PARTIAL
    assert result.fields == claim.fields

    assert any(
        warning.startswith("REPORTING_DATE_BEFORE_ACCIDENT:")
        for warning in result.warnings
    )


def test_partial_textract_job_cannot_succeed():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    response = build_synthetic_textract_response(claim)

    response["JobStatus"] = "PARTIAL_SUCCESS"

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.status == ProcessingStatus.PARTIAL


def test_incomplete_pagination_cannot_succeed():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    response = build_synthetic_textract_response(claim)

    response["NextToken"] = "unretrieved-results"

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.status == ProcessingStatus.PARTIAL


def test_missing_required_confidence():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    response = build_synthetic_textract_response(claim)

    for block in response["Blocks"]:
        if block["Id"] == "answer-policy_number":
            del block["Confidence"]

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.status == ProcessingStatus.PARTIAL

    assert "MISSING_CONFIDENCE: policy_number" in result.warnings


def test_low_confidence_is_preserved():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    response = build_synthetic_textract_response(claim)

    for block in response["Blocks"]:
        if block["BlockType"] == "QUERY_RESULT":
            block["Confidence"] = 50.0

    result = process_document(
        claim.claim_id,
        response,
        reference_date=REFERENCE_DATE,
    )

    assert result.overall_confidence == pytest.approx(0.5)
    assert result.status == ProcessingStatus.SUCCESS
