from datetime import date

import pytest

from src.contracts.document import NormalizedClaimFields
from src.documents.synthetic_data import generate_claim
from src.normalization.normalizer import NormalizationResult
from src.normalization.validator import (
    REQUIRED_FIELDS,
    validate_claim,
)

REFERENCE_DATE = date(2026, 11, 30)


@pytest.fixture
def complete_result():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    return NormalizationResult(fields=claim.fields)


def test_required_fields_exist_in_contract():
    assert set(REQUIRED_FIELDS).issubset(NormalizedClaimFields.model_fields)


def test_complete_claim(complete_result):
    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert result.is_valid
    assert result.issues == []
    assert result.missing_required_fields == []


@pytest.mark.parametrize("field_name", REQUIRED_FIELDS)
def test_missing_required_field(
    complete_result,
    field_name,
):
    setattr(complete_result.fields, field_name, None)

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert not result.is_valid
    assert field_name in result.missing_required_fields


@pytest.mark.parametrize(
    "field_name",
    [
        "external_claim_number",
        "vehicle_color",
        "police_report_available",
        "witness_available",
        "injuries_reported",
    ],
)
def test_missing_optional_field(
    complete_result,
    field_name,
):
    setattr(complete_result.fields, field_name, None)

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert result.is_valid


def test_reporting_date_before_accident():
    claim = generate_claim(
        index=3,
        seed=42,
        scenario="inconsistent",
    )

    result = validate_claim(
        NormalizationResult(fields=claim.fields),
        REFERENCE_DATE,
    )

    assert not result.is_valid

    assert "REPORTING_DATE_BEFORE_ACCIDENT" in {issue.code for issue in result.issues}


def test_future_accident_date(complete_result):
    complete_result.fields.accident_date = date(2027, 1, 1)

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert "FUTURE_ACCIDENT_DATE" in {issue.code for issue in result.issues}


def test_future_reporting_date(complete_result):
    complete_result.fields.date_reported = date(2027, 1, 1)

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert "FUTURE_REPORTING_DATE" in {issue.code for issue in result.issues}


def test_vehicle_year_after_accident(complete_result):
    complete_result.fields.vehicle_year = 2027

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert "VEHICLE_YEAR_AFTER_ACCIDENT" in {issue.code for issue in result.issues}


def test_conflicting_extraction(complete_result):
    complete_result.conflicting_fields = ["claimed_amount"]

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert not result.is_valid

    assert "CONFLICTING_EXTRACTION" in {issue.code for issue in result.issues}


def test_invalid_extraction(complete_result):
    complete_result.invalid_fields = ["vehicle_year"]

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert not result.is_valid

    assert "INVALID_EXTRACTION" in {issue.code for issue in result.issues}


@pytest.mark.parametrize(
    "warning",
    [
        "Textract returned PARTIAL_SUCCESS",
        "Textract response pagination is incomplete",
        "Missing VALUE block: value-1",
        "Missing ANSWER block: answer-1",
        "Invalid ANSWER block: answer-1",
        "Textract warning: example",
        "Encountered QUERY block without alias",
    ],
)
def test_incomplete_extraction(
    complete_result,
    warning,
):
    complete_result.warnings = [warning]

    result = validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert not result.is_valid

    assert "INCOMPLETE_EXTRACTION" in {issue.code for issue in result.issues}


def test_validation_does_not_modify_fields(
    complete_result,
):
    original = complete_result.fields.model_copy(deep=True)

    validate_claim(
        complete_result,
        REFERENCE_DATE,
    )

    assert complete_result.fields == original


def test_empty_claim():
    result = validate_claim(
        NormalizationResult(),
        REFERENCE_DATE,
    )

    assert not result.is_valid

    assert set(result.missing_required_fields) == set(REQUIRED_FIELDS)
