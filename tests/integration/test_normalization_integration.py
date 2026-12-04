import json
from datetime import date
from pathlib import Path

import pytest

from src.documents.queries import CLAIM_QUERIES
from src.documents.synthetic_data import generate_claim
from src.documents.textract_parser import (
    parse_textract_response,
)
from src.normalization.normalizer import (
    NormalizationResult,
    normalize_textract_result,
)

pytestmark = pytest.mark.integration

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "textract_response.json"
)


def test_parser_to_normalizer():
    response = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    parsed = parse_textract_response(response)
    result = normalize_textract_result(parsed)

    assert result.fields.policy_number == "MOT-2026-00003"

    assert result.field_confidences["policy_number"] == pytest.approx(0.985)

    assert result.selected_sources["policy_number"] == "form"

    assert result.conflicting_fields == []

    assert "claimed_amount" in result.missing_fields

    assert len(result.missing_fields) == 17


def test_pipeline_serialization(tmp_path):
    response = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    result = normalize_textract_result(parse_textract_response(response))

    output = tmp_path / "normalized.json"

    output.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    restored = NormalizationResult.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert restored == result


def build_synthetic_textract_response(claim):
    blocks = []

    for field_name, value in claim.fields.model_dump().items():
        query_id = f"query-{field_name}"
        answer_id = f"answer-{field_name}"

        query = {
            "BlockType": "QUERY",
            "Id": query_id,
            "Page": 1,
            "Query": {
                "Text": CLAIM_QUERIES[field_name],
                "Alias": field_name,
            },
        }

        if value is not None:
            if isinstance(value, bool):
                text = "Yes" if value else "No"

            elif isinstance(value, date):
                text = value.strftime("%d/%m/%Y")

            elif isinstance(value, float):
                text = f"{value:,.2f}"

            else:
                text = str(value)

            query["Relationships"] = [
                {
                    "Type": "ANSWER",
                    "Ids": [answer_id],
                }
            ]

            blocks.append(
                {
                    "BlockType": "QUERY_RESULT",
                    "Id": answer_id,
                    "Text": text,
                    "Confidence": 98.0,
                    "Page": 1,
                }
            )

        blocks.append(query)

    return {
        "JobStatus": "SUCCEEDED",
        "DocumentMetadata": {"Pages": 1},
        "Blocks": blocks,
    }


@pytest.mark.parametrize(
    "scenario",
    [
        "complete",
        "incomplete",
        "inconsistent",
    ],
)
def test_synthetic_claim_normalization(scenario):
    claim = generate_claim(
        index=3,
        seed=42,
        scenario=scenario,
    )

    response = build_synthetic_textract_response(claim)

    parsed = parse_textract_response(response)

    result = normalize_textract_result(parsed)

    assert result.fields == claim.fields

    assert result.conflicting_fields == []
    assert result.invalid_fields == []

    assert set(result.missing_fields) == set(claim.intentionally_missing_fields)


def test_inconsistent_dates_are_not_silently_corrected():
    claim = generate_claim(
        index=3,
        seed=42,
        scenario="inconsistent",
    )

    response = build_synthetic_textract_response(claim)

    result = normalize_textract_result(parse_textract_response(response))

    assert result.fields.date_reported < result.fields.accident_date

    assert result.fields == claim.fields
