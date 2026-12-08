from datetime import date

import pytest

from src.documents.textract_parser import (
    ExtractedField,
    ParsedTextractResult,
)
from src.normalization.normalizer import (
    NormalizationResult,
    normalize_field_value,
    normalize_textract_result,
)


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        (
            "accident_date",
            "09/07/2026",
            date(2026, 7, 9),
        ),
        (
            "date_reported",
            "2026-07-10",
            date(2026, 7, 10),
        ),
        (
            "accident_date",
            "09-07-2026",
            date(2026, 7, 9),
        ),
        (
            "accident_date",
            "9 July 2026",
            date(2026, 7, 9),
        ),
        ("claimed_amount", "6,283.00", 6283.0),
        ("claimed_amount", "1500", 1500.0),
        ("claimed_amount", "0.00", 0.0),
        ("vehicle_year", "2025", 2025),
        ("currency", "eur", "EUR"),
        ("police_report_available", "Yes", True),
        ("police_report_available", "No", False),
        ("witness_available", "TRUE", True),
        ("injuries_reported", "false", False),
        ("claimant_name", "  Emma   Martin ", "Emma Martin"),
        ("policy_number", "", None),
        ("policy_number", "N/A", None),
        ("policy_number", "Unknown", None),
        ("claimed_amount", "-", None),
        ("witness_available", "", None),
    ],
)
def test_normalize_field_value(field, raw, expected):
    result = normalize_field_value(field, raw)

    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("accident_date", "31/02/2026"),
        ("accident_date", "yesterday"),
        ("claimed_amount", "-500"),
        ("claimed_amount", "1,2,3"),
        ("claimed_amount", "NaN"),
        ("claimed_amount", "Infinity"),
        ("claimed_amount", "6.283,00"),
        ("claimed_amount", "500 EUR"),
        ("vehicle_year", "twenty"),
        ("vehicle_year", "25"),
        ("currency", "EURO"),
        ("currency", "123"),
        ("witness_available", "maybe"),
        ("witness_available", "SELECTED"),
    ],
)
def test_invalid_field_value(field, raw):
    with pytest.raises(ValueError):
        normalize_field_value(field, raw)


def make_candidate(
    name,
    value,
    confidence=0.95,
    source="query",
):
    return ExtractedField(
        field_name=name,
        value=value,
        confidence=confidence,
        source=source,
    )


def test_normalize_query_candidate():
    parsed = ParsedTextractResult(
        query_fields=[
            make_candidate(
                "policy_number",
                "MOT-2026-00003",
            )
        ]
    )

    result = normalize_textract_result(parsed)

    assert result.fields.policy_number == "MOT-2026-00003"

    assert result.field_confidences["policy_number"] == 0.95

    assert result.selected_sources["policy_number"] == "query"


def test_normalize_form_candidate():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Manufacturing Year:",
                "2025",
                source="form",
            )
        ]
    )

    result = normalize_textract_result(parsed)

    assert result.fields.vehicle_year == 2025


def test_equivalent_values_do_not_conflict():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Claimed Amount",
                "6,283.00",
                0.98,
                "form",
            )
        ],
        query_fields=[
            make_candidate(
                "claimed_amount",
                "6283",
                0.96,
            )
        ],
    )

    result = normalize_textract_result(parsed)

    assert result.fields.claimed_amount == 6283.0
    assert result.conflicting_fields == []

    assert result.field_confidences["claimed_amount"] == 0.98


def test_conflicting_values_are_flagged():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Claimed Amount",
                "6283",
                0.98,
                "form",
            )
        ],
        query_fields=[
            make_candidate(
                "claimed_amount",
                "8283",
                0.96,
            )
        ],
    )

    result = normalize_textract_result(parsed)

    assert result.fields.claimed_amount == 6283.0

    assert result.conflicting_fields == ["claimed_amount"]

    assert "Conflicting values for claimed_amount" in result.warnings


def test_query_wins_confidence_tie():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Policy Number",
                "POL-001",
                0.95,
                "form",
            )
        ],
        query_fields=[
            make_candidate(
                "policy_number",
                "POL-002",
                0.95,
            )
        ],
    )

    result = normalize_textract_result(parsed)

    assert result.fields.policy_number == "POL-002"

    assert result.selected_sources["policy_number"] == "query"

    assert result.conflicting_fields == ["policy_number"]


def test_valid_candidate_beats_invalid_candidate():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Claimed Amount",
                "ABC",
                0.99,
                "form",
            )
        ],
        query_fields=[
            make_candidate(
                "claimed_amount",
                "6283",
                0.85,
            )
        ],
    )

    result = normalize_textract_result(parsed)

    assert result.fields.claimed_amount == 6283.0

    assert result.invalid_fields == ["claimed_amount"]


def test_contract_validation_rejects_invalid_year():
    parsed = ParsedTextractResult(
        query_fields=[
            make_candidate(
                "vehicle_year",
                "1800",
            )
        ]
    )

    result = normalize_textract_result(parsed)

    assert result.fields.vehicle_year is None
    assert "vehicle_year" in result.invalid_fields
    assert "vehicle_year" in result.missing_fields


def test_missing_confidence_is_not_invented():
    parsed = ParsedTextractResult(
        query_fields=[
            make_candidate(
                "policy_number",
                "POL-001",
                confidence=None,
            )
        ]
    )

    result = normalize_textract_result(parsed)

    assert result.fields.policy_number == "POL-001"

    assert "policy_number" not in (result.field_confidences)


def test_known_confidence_beats_missing_confidence():
    parsed = ParsedTextractResult(
        form_fields=[
            make_candidate(
                "Policy Number",
                "POL-001",
                None,
                "form",
            )
        ],
        query_fields=[
            make_candidate(
                "policy_number",
                "POL-002",
                0.80,
            )
        ],
    )

    result = normalize_textract_result(parsed)

    assert result.fields.policy_number == "POL-002"


def test_false_is_not_missing():
    parsed = ParsedTextractResult(
        query_fields=[
            make_candidate(
                "police_report_available",
                "No",
            )
        ]
    )

    result = normalize_textract_result(parsed)

    assert result.fields.police_report_available is False

    assert "police_report_available" not in (result.missing_fields)


def test_zero_amount_is_not_missing():
    parsed = ParsedTextractResult(query_fields=[make_candidate("claimed_amount", "0")])

    result = normalize_textract_result(parsed)

    assert result.fields.claimed_amount == 0.0
    assert "claimed_amount" not in result.missing_fields


def test_unknown_field_is_ignored():
    parsed = ParsedTextractResult(query_fields=[make_candidate("unknown_field", "ABC")])

    result = normalize_textract_result(parsed)

    assert len(result.missing_fields) == 18

    assert "Unmapped field: unknown_field" in result.warnings


def test_parser_warnings_are_preserved():
    parsed = ParsedTextractResult(warnings=["Textract returned PARTIAL_SUCCESS"])

    result = normalize_textract_result(parsed)

    assert "Textract returned PARTIAL_SUCCESS" in result.warnings


def test_empty_result():
    result = normalize_textract_result(ParsedTextractResult())

    assert len(result.missing_fields) == 18
    assert result.field_confidences == {}
    assert result.conflicting_fields == []
    assert result.invalid_fields == []


def test_serialization():
    parsed = ParsedTextractResult(
        query_fields=[
            make_candidate(
                "accident_date",
                "09/07/2026",
            )
        ]
    )

    result = normalize_textract_result(parsed)

    restored = NormalizationResult.model_validate_json(result.model_dump_json())

    assert restored == result
