import json
from pathlib import Path

import pytest

from src.documents.queries import CLAIM_QUERIES
from src.documents.textract_parser import (
    ParsedTextractResult,
    parse_textract_response,
)

pytestmark = pytest.mark.integration

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "textract_response.json"
)


@pytest.fixture
def response():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_complete_parsing_workflow(
    response,
    tmp_path,
):
    result = parse_textract_response(response)

    output = tmp_path / "parsed_result.json"

    output.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    restored = ParsedTextractResult.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert restored == result
    assert restored.page_count == 1
    assert len(restored.form_fields) == 1
    assert len(restored.query_fields) == 1
    assert restored.warnings == []


def test_paginated_block_relationships(response):
    blocks = response["Blocks"]

    first_response = {
        "JobStatus": "SUCCEEDED",
        "DocumentMetadata": {"Pages": 1},
        "NextToken": "next-page",
        "Blocks": blocks[:3],
    }

    second_response = {
        "JobStatus": "SUCCEEDED",
        "DocumentMetadata": {"Pages": 1},
        "Blocks": blocks[3:],
    }

    combined = parse_textract_response([first_response, second_response])

    original = parse_textract_response(response)

    assert combined == original


def test_query_answer_across_api_pages(response):
    blocks = response["Blocks"]

    first_response = {
        "JobStatus": "SUCCEEDED",
        "NextToken": "next-page",
        "Blocks": [block for block in blocks if block["BlockType"] != "QUERY_RESULT"],
    }

    second_response = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [block for block in blocks if block["BlockType"] == "QUERY_RESULT"],
    }

    result = parse_textract_response([first_response, second_response])

    assert result.query_fields[0].value == ("MOT-2026-00003")

    assert "policy_number" not in (result.unanswered_queries)

    assert result.warnings == []


def test_query_contract_compatibility(response):
    result = parse_textract_response(response)

    for field in result.query_fields:
        assert field.field_name in CLAIM_QUERIES

    for alias in result.unanswered_queries:
        assert alias in CLAIM_QUERIES


def test_form_and_query_candidates_are_preserved(
    response,
):
    result = parse_textract_response(response)

    form = result.form_fields[0]
    query = result.query_fields[0]

    assert form.value == query.value

    assert form.source == "form"
    assert query.source == "query"

    assert form.confidence != query.confidence

    assert len(result.all_fields) == 2


def test_multipage_document_metadata(response):
    response["DocumentMetadata"]["Pages"] = 2

    response["Blocks"].append(
        {
            "BlockType": "LINE",
            "Id": "line-page-2",
            "Text": "Additional information",
            "Page": 2,
        }
    )

    result = parse_textract_response(response)

    assert result.page_count == 2

    assert "Additional information" in result.raw_text
