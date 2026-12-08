import json
from pathlib import Path

import pytest

from src.documents.textract_parser import (
    ParsedTextractResult,
    build_block_index,
    extract_block_text,
    get_relationship_ids,
    normalize_confidence,
    parse_textract_response,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "textract_response.json"
)


@pytest.fixture
def response():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (100, 1.0),
        (0, 0.0),
        (50, 0.5),
        (98.5, 0.985),
        (None, None),
    ],
)
def test_normalize_confidence(raw, expected):
    assert normalize_confidence(raw) == expected


@pytest.mark.parametrize("value", [-1, 101])
def test_invalid_confidence(value):
    with pytest.raises(ValueError):
        normalize_confidence(value)


def test_block_index(response):
    index = build_block_index(response["Blocks"])

    assert index["key-1"]["BlockType"] == ("KEY_VALUE_SET")

    assert index["answer-1"]["Text"] == ("MOT-2026-00003")


def test_block_index_ignores_missing_ids():
    assert build_block_index([{"BlockType": "WORD"}]) == {}


def test_relationship_ids(response):
    index = build_block_index(response["Blocks"])

    assert get_relationship_ids(index["key-1"], "CHILD") == ["word-1", "word-2"]

    assert get_relationship_ids(index["key-1"], "VALUE") == ["value-1"]


def test_missing_relationship():
    assert get_relationship_ids({}, "CHILD") == []


def test_extract_block_text(response):
    index = build_block_index(response["Blocks"])

    assert (
        extract_block_text(
            index["key-1"],
            index,
        )
        == "Policy Number"
    )


def test_missing_child_block():
    block = {
        "Relationships": [
            {
                "Type": "CHILD",
                "Ids": ["missing"],
            }
        ]
    }

    assert extract_block_text(block, {}) == ""


@pytest.mark.parametrize(
    "status",
    ["SELECTED", "NOT_SELECTED"],
)
def test_selection_element(status):
    block = {
        "Relationships": [
            {
                "Type": "CHILD",
                "Ids": ["selection"],
            }
        ]
    }

    index = {
        "selection": {
            "BlockType": "SELECTION_ELEMENT",
            "SelectionStatus": status,
        }
    }

    assert extract_block_text(block, index) == status


def test_form_extraction(response):
    result = parse_textract_response(response)

    assert len(result.form_fields) == 1

    field = result.form_fields[0]

    assert field.field_name == "Policy Number"
    assert field.value == "MOT-2026-00003"
    assert field.confidence == pytest.approx(0.985)
    assert field.source == "form"
    assert field.page == 1


def test_query_extraction(response):
    result = parse_textract_response(response)

    assert len(result.query_fields) == 1

    field = result.query_fields[0]

    assert field.field_name == "policy_number"
    assert field.value == "MOT-2026-00003"
    assert field.confidence == pytest.approx(0.978)
    assert field.source == "query"


def test_unanswered_query(response):
    result = parse_textract_response(response)

    assert result.unanswered_queries == ["claimed_amount"]


def test_raw_text(response):
    result = parse_textract_response(response)

    assert result.raw_text == ("Policy Number MOT-2026-00003")


def test_page_count(response):
    result = parse_textract_response(response)

    assert result.page_count == 1


def test_all_fields(response):
    result = parse_textract_response(response)

    assert len(result.all_fields) == 2


def test_empty_response():
    result = parse_textract_response({})

    assert result.form_fields == []
    assert result.query_fields == []
    assert result.raw_text == ""
    assert result.page_count == 0


def test_empty_response_list():
    result = parse_textract_response([])

    assert result.all_fields == []


def test_missing_value_block(response):
    response["Blocks"] = [
        block for block in response["Blocks"] if block["Id"] != "value-1"
    ]

    result = parse_textract_response(response)

    assert result.form_fields == []

    assert "Missing VALUE block: value-1" in result.warnings


def test_missing_answer_block(response):
    response["Blocks"] = [
        block for block in response["Blocks"] if block["Id"] != "answer-1"
    ]

    result = parse_textract_response(response)

    assert result.query_fields == []

    assert "policy_number" in (result.unanswered_queries)

    assert "Missing ANSWER block: answer-1" in result.warnings


def test_empty_query_answer(response):
    for block in response["Blocks"]:
        if block["Id"] == "answer-1":
            block["Text"] = " "

    result = parse_textract_response(response)

    assert result.query_fields == []

    assert "policy_number" in (result.unanswered_queries)


def test_missing_query_alias(response):
    for block in response["Blocks"]:
        if block["Id"] == "query-1":
            del block["Query"]["Alias"]

    result = parse_textract_response(response)

    assert result.query_fields == []

    assert "Encountered QUERY block without alias" in result.warnings


def test_invalid_answer_type(response):
    for block in response["Blocks"]:
        if block["Id"] == "answer-1":
            block["BlockType"] = "WORD"

    result = parse_textract_response(response)

    assert result.query_fields == []

    assert "Invalid ANSWER block: answer-1" in result.warnings


def test_missing_confidence(response):
    for block in response["Blocks"]:
        if block["Id"] == "answer-1":
            del block["Confidence"]

    result = parse_textract_response(response)

    assert result.query_fields[0].confidence is None


def test_multiple_query_answers(response):
    response["Blocks"].append(
        {
            "BlockType": "QUERY_RESULT",
            "Id": "answer-extra",
            "Text": "MOT-2026-99999",
            "Confidence": 60,
            "Page": 1,
        }
    )

    for block in response["Blocks"]:
        if block["Id"] == "query-1":
            block["Relationships"][0]["Ids"].append("answer-extra")

    result = parse_textract_response(response)

    assert len(result.query_fields) == 2

    assert {field.value for field in result.query_fields} == {
        "MOT-2026-00003",
        "MOT-2026-99999",
    }


def test_partial_success(response):
    response["JobStatus"] = "PARTIAL_SUCCESS"

    result = parse_textract_response(response)

    assert "Textract returned PARTIAL_SUCCESS" in result.warnings

    assert result.all_fields


@pytest.mark.parametrize(
    "status",
    ["FAILED", "IN_PROGRESS"],
)
def test_invalid_job_status(status):
    with pytest.raises(
        ValueError,
        match="Cannot parse Textract job",
    ):
        parse_textract_response({"JobStatus": status})


def test_incomplete_pagination(response):
    response["NextToken"] = "remaining-results"

    result = parse_textract_response(response)

    assert "Textract response pagination is incomplete" in result.warnings


def test_serialization(response):
    result = parse_textract_response(response)

    restored = ParsedTextractResult.model_validate_json(result.model_dump_json())

    assert restored == result
