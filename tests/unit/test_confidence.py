import pytest

from src.documents.confidence import (
    calculate_document_confidence,
)
from src.documents.synthetic_data import generate_claim
from src.normalization.normalizer import NormalizationResult
from src.normalization.validator import REQUIRED_FIELDS


@pytest.fixture
def complete_result():
    claim = generate_claim(
        index=1,
        seed=42,
        scenario="complete",
    )

    return NormalizationResult(
        fields=claim.fields,
        field_confidences={name: 0.95 for name in REQUIRED_FIELDS},
    )


def test_complete_document_confidence(complete_result):
    result = calculate_document_confidence(complete_result)

    assert result.overall_confidence == pytest.approx(0.95)
    assert result.required_field_coverage == 1.0
    assert result.confidence_coverage == 1.0

    assert result.minimum_required_confidence == 0.95


def test_missing_field_reduces_confidence(
    complete_result,
):
    complete_result.fields.policy_number = None

    result = calculate_document_confidence(complete_result)

    expected = 0.95 * 12 / 13

    assert result.overall_confidence == pytest.approx(expected)

    assert result.required_field_coverage == pytest.approx(12 / 13)

    assert result.minimum_required_confidence == 0.0


def test_missing_confidence(complete_result):
    del complete_result.field_confidences["policy_number"]

    result = calculate_document_confidence(complete_result)

    assert result.required_field_coverage == 1.0

    assert result.confidence_coverage == pytest.approx(12 / 13)

    assert result.missing_confidence_fields == ["policy_number"]


def test_optional_field_does_not_affect_confidence(
    complete_result,
):
    complete_result.fields.vehicle_color = None

    result = calculate_document_confidence(complete_result)

    assert result.overall_confidence == pytest.approx(0.95)


def test_low_confidence_field(complete_result):
    complete_result.field_confidences["policy_number"] = 0.20

    result = calculate_document_confidence(complete_result)

    assert result.minimum_required_confidence == 0.20

    assert result.overall_confidence == pytest.approx((12 * 0.95 + 0.20) / 13)


def test_empty_document():
    result = calculate_document_confidence(NormalizationResult())

    assert result.overall_confidence == 0.0
    assert result.required_field_coverage == 0.0
    assert result.confidence_coverage == 0.0
    assert result.mean_extracted_confidence is None


def test_all_confidences_missing(complete_result):
    complete_result.field_confidences = {}

    result = calculate_document_confidence(complete_result)

    assert result.overall_confidence == 0.0
    assert result.required_field_coverage == 1.0
    assert result.confidence_coverage == 0.0

    assert set(result.missing_confidence_fields) == set(REQUIRED_FIELDS)


def test_zero_amount_is_not_missing(complete_result):
    complete_result.fields.claimed_amount = 0.0

    result = calculate_document_confidence(complete_result)

    assert result.required_field_coverage == 1.0
