from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.contracts.common import S3ObjectReference
from src.documents.handler import (
    build_request_token,
    lambda_handler,
)
from src.documents.textract_client import TextractJobError


@pytest.fixture
def document():
    return S3ObjectReference(
        bucket="test-bucket",
        key="claims/CLM-001/documents/claim.pdf",
        version_id="version-1",
    )


@pytest.fixture
def start_event(document):
    return {
        "action": "start",
        "claim_id": "CLM-001",
        "execution_id": "execution-001",
        "document": document.model_dump(mode="json"),
    }


def test_request_token_is_deterministic(document):
    first = build_request_token("CLM-001", document, "execution-001")

    second = build_request_token("CLM-001", document, "execution-001")

    assert first == second
    assert len(first) == 64


def test_new_execution_changes_token(document):
    first = build_request_token("CLM-001", document, "execution-001")

    second = build_request_token("CLM-001", document, "execution-002")

    assert first != second


def test_new_document_version_changes_token(document):
    first = build_request_token("CLM-001", document, "execution-001")

    updated = document.model_copy(update={"version_id": "version-2"})

    second = build_request_token("CLM-001", updated, "execution-001")

    assert first != second


def test_start_action(start_event):
    with (
        patch(
            "src.documents.handler.get_settings",
            return_value=SimpleNamespace(claims_bucket="test-bucket"),
        ),
        patch("src.documents.handler.TextractClient") as factory,
    ):
        client = factory.return_value
        client.start_analysis.return_value = "job-123"

        result = lambda_handler(start_event, None)

    assert result == {
        "claim_id": "CLM-001",
        "job_id": "job-123",
        "status": "SUBMITTED",
    }

    client.start_analysis.assert_called_once()

    token = client.start_analysis.call_args.kwargs["client_request_token"]

    assert len(token) == 64


def test_start_rejects_wrong_bucket(start_event):
    with patch(
        "src.documents.handler.get_settings",
        return_value=SimpleNamespace(claims_bucket="another-bucket"),
    ):
        with pytest.raises(
            ValueError,
            match="Unexpected document bucket",
        ):
            lambda_handler(start_event, None)


def test_start_requires_document_version(start_event):
    start_event["document"]["version_id"] = None

    with patch(
        "src.documents.handler.get_settings",
        return_value=SimpleNamespace(claims_bucket="test-bucket"),
    ):
        with pytest.raises(
            ValueError,
            match="version ID",
        ):
            lambda_handler(start_event, None)


@pytest.mark.parametrize(
    "status",
    [
        "IN_PROGRESS",
        "SUCCEEDED",
        "PARTIAL_SUCCESS",
        "FAILED",
    ],
)
def test_poll_action(status):
    with patch("src.documents.handler.TextractClient") as factory:
        factory.return_value.get_job_status.return_value = {
            "JobStatus": status,
            "Blocks": [{"Id": "example"}],
        }

        result = lambda_handler(
            {
                "action": "poll",
                "job_id": "job-123",
            },
            None,
        )

    assert result["status"] == status
    assert result["job_id"] == "job-123"
    assert "Blocks" not in result


def test_poll_rejects_unknown_status():
    with patch("src.documents.handler.TextractClient") as factory:
        factory.return_value.get_job_status.return_value = {
            "JobStatus": "UNKNOWN",
        }

        with pytest.raises(TextractJobError):
            lambda_handler(
                {
                    "action": "poll",
                    "job_id": "job-123",
                },
                None,
            )


def test_unsupported_action():
    with pytest.raises(
        ValueError,
        match="Unsupported document action",
    ):
        lambda_handler(
            {"action": "unknown"},
            None,
        )
