import json
from pathlib import Path

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.contracts.enums import ProcessingStatus
from src.documents.processor import process_document

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "textract_response.json"
)


@pytest.fixture
def response():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_partial_document(response):
    result = process_document(
        "CLM-00003",
        response,
    )

    assert result.status == ProcessingStatus.PARTIAL

    assert result.fields.policy_number == "MOT-2026-00003"

    assert result.overall_confidence == pytest.approx(0.985 / 13)


def test_empty_document():
    result = process_document(
        "CLM-00001",
        {"Blocks": []},
    )

    assert result.status == ProcessingStatus.FAILED
    assert result.overall_confidence == 0.0


def test_claim_id_preserved(response):
    result = process_document(
        "CLM-00003",
        response,
    )

    assert result.claim_id == "CLM-00003"


def test_raw_result_reference(response):
    reference = S3ObjectReference(
        bucket="insurance-test",
        key="results/CLM-00003/textract.json",
    )

    result = process_document(
        "CLM-00003",
        response,
        raw_result=reference,
    )

    assert result.raw_result == reference


def test_processing_time(response):
    result = process_document(
        "CLM-00003",
        response,
    )

    assert result.processing_time_ms >= 0


def test_failed_textract_job():
    with pytest.raises(ValueError):
        process_document(
            "CLM-00001",
            {"JobStatus": "FAILED"},
        )


def test_document_result_serialization(response):
    result = process_document(
        "CLM-00003",
        response,
    )

    restored = DocumentResult.model_validate_json(result.model_dump_json())

    assert restored == result
