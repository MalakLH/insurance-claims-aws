import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.contracts.common import S3ObjectReference
from src.documents.handler import lambda_handler

pytestmark = pytest.mark.integration

RAW_RESPONSE = Path("data/generated/textract_smoke/CLM-00001/raw_textract.json")

GROUND_TRUTH = Path("data/generated/dataset/claims/CLM-00001/ground_truth.json")


@pytest.mark.skipif(
    not RAW_RESPONSE.exists() or not GROUND_TRUTH.exists(),
    reason="Local real Textract evaluation artifacts unavailable",
)
def test_finalize_real_textract_response():
    responses = json.loads(RAW_RESPONSE.read_text(encoding="utf-8"))

    truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))

    uploaded = {}

    def capture_upload(data, key):
        uploaded[key] = data

        return S3ObjectReference(
            bucket="test-bucket",
            key=key,
            version_id="test-version",
        )

    with (
        patch("src.documents.handler.TextractClient") as textract_factory,
        patch("src.documents.handler.S3Storage") as storage_factory,
    ):
        textract_factory.return_value.fetch_results.return_value = responses

        storage_factory.return_value.upload_json.side_effect = capture_upload

        output = lambda_handler(
            {
                "action": "finalize",
                "claim_id": "CLM-00001",
                "job_id": "test-job",
            },
            None,
        )

    result = output["document_result"]

    assert output["status"] == "success"
    assert result["fields"] == truth["fields"]
    assert result["missing_fields"] == []
    assert result["warnings"] == []
    assert result["overall_confidence"] >= 0.95

    assert len(uploaded) == 2

    assert (
        uploaded["claims/CLM-00001/results/documents/test-job/raw_textract.json"]
        == responses
    )

    assert (
        uploaded["claims/CLM-00001/results/documents/test-job/document_result.json"]
        == result
    )
