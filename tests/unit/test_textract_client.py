from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError

from src.contracts.common import S3ObjectReference
from src.documents.textract_client import (
    TextractClient,
    TextractJobError,
    TextractTimeoutError,
)


@pytest.fixture
def textract():
    with patch("src.documents.textract_client.get_aws_client") as factory:
        service = TextractClient()
        yield service, factory.return_value


@pytest.fixture
def document():
    return S3ObjectReference(
        bucket="test-claims-bucket",
        key="claims/test/claim.pdf",
        version_id="version-1",
    )


def test_start_analysis(textract, document):
    service, client = textract

    client.start_document_analysis.return_value = {
        "JobId": "job-123",
    }

    assert service.start_analysis(document) == "job-123"

    arguments = client.start_document_analysis.call_args.kwargs

    assert arguments["DocumentLocation"] == {
        "S3Object": {
            "Bucket": document.bucket,
            "Name": document.key,
            "Version": document.version_id,
        }
    }

    assert arguments["FeatureTypes"] == [
        "FORMS",
        "QUERIES",
    ]

    assert len(arguments["QueriesConfig"]["Queries"]) == 18


def test_start_analysis_without_version(textract):
    service, client = textract

    client.start_document_analysis.return_value = {
        "JobId": "job-123",
    }

    document = S3ObjectReference(
        bucket="test-bucket",
        key="claim.pdf",
    )

    service.start_analysis(document)

    arguments = client.start_document_analysis.call_args.kwargs

    assert "Version" not in (arguments["DocumentLocation"]["S3Object"])


def test_get_job_status(textract):
    service, client = textract

    client.get_document_analysis.return_value = {
        "JobStatus": "IN_PROGRESS",
    }

    result = service.get_job_status("job-123")

    assert result["JobStatus"] == "IN_PROGRESS"

    client.get_document_analysis.assert_called_once_with(
        JobId="job-123",
        MaxResults=1000,
    )


def test_wait_until_success(textract):
    service, client = textract

    client.get_document_analysis.side_effect = [
        {"JobStatus": "IN_PROGRESS"},
        {"JobStatus": "IN_PROGRESS"},
        {"JobStatus": "SUCCEEDED", "Blocks": []},
    ]

    with patch("src.documents.textract_client.time.sleep"):
        response = service.wait_for_completion("job-123")

    assert response["JobStatus"] == "SUCCEEDED"
    assert client.get_document_analysis.call_count == 3


def test_partial_success(textract):
    service, client = textract

    client.get_document_analysis.return_value = {
        "JobStatus": "PARTIAL_SUCCESS",
        "Blocks": [],
    }

    response = service.wait_for_completion("job-123")

    assert response["JobStatus"] == "PARTIAL_SUCCESS"


def test_failed_job(textract):
    service, client = textract

    client.get_document_analysis.return_value = {
        "JobStatus": "FAILED",
        "StatusMessage": "Invalid document",
    }

    with pytest.raises(
        TextractJobError,
        match="Invalid document",
    ):
        service.wait_for_completion("job-123")


def test_unknown_status(textract):
    service, client = textract

    client.get_document_analysis.return_value = {
        "JobStatus": "UNKNOWN",
    }

    with pytest.raises(
        TextractJobError,
        match="Unexpected",
    ):
        service.wait_for_completion("job-123")


def test_polling_timeout(textract):
    service, client = textract

    client.get_document_analysis.return_value = {
        "JobStatus": "IN_PROGRESS",
    }

    with pytest.raises(TextractTimeoutError):
        service.wait_for_completion(
            "job-123",
            timeout_seconds=0.02,
            poll_interval_seconds=0.005,
        )


@pytest.mark.parametrize(
    "timeout,interval",
    [(0, 3), (-1, 3), (300, 0), (300, -1)],
)
def test_invalid_polling_parameters(
    textract,
    timeout,
    interval,
):
    service, client = textract

    with pytest.raises(ValueError):
        service.wait_for_completion(
            "job-123",
            timeout_seconds=timeout,
            poll_interval_seconds=interval,
        )

    client.get_document_analysis.assert_not_called()


def test_single_page_results(textract):
    service, client = textract

    response = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [{"Id": "block-1"}],
    }

    results = service.fetch_results(
        "job-123",
        first_response=response,
    )

    assert results == [response]

    client.get_document_analysis.assert_not_called()


def test_paginated_results(textract):
    service, client = textract

    first = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [{"Id": "block-1"}],
        "NextToken": "token-1",
    }

    second = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [{"Id": "block-2"}],
        "NextToken": "token-2",
    }

    third = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [{"Id": "block-3"}],
    }

    client.get_document_analysis.side_effect = [
        second,
        third,
    ]

    results = service.fetch_results(
        "job-123",
        first_response=first,
    )

    assert results == [first, second, third]

    assert client.get_document_analysis.call_count == 2

    client.get_document_analysis.assert_called_with(
        JobId="job-123",
        MaxResults=1000,
        NextToken="token-2",
    )


def test_fetch_without_first_response(textract):
    service, client = textract

    response = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [],
    }

    client.get_document_analysis.return_value = response

    assert service.fetch_results("job-123") == [response]


def test_repeated_pagination_token(textract):
    service, client = textract

    response = {
        "JobStatus": "SUCCEEDED",
        "NextToken": "repeated-token",
    }

    client.get_document_analysis.return_value = response

    with pytest.raises(
        TextractJobError,
        match="Repeated",
    ):
        service.fetch_results(
            "job-123",
            first_response=response,
        )


def test_fetch_rejects_incomplete_job(textract):
    service, _ = textract

    with pytest.raises(TextractJobError):
        service.fetch_results(
            "job-123",
            first_response={
                "JobStatus": "IN_PROGRESS",
            },
        )


def test_invalid_fetch_timeout(textract):
    service, _ = textract

    with pytest.raises(ValueError):
        service.fetch_results(
            "job-123",
            timeout_seconds=0,
        )


def test_pagination_timeout(textract):
    service, _ = textract

    response = {
        "JobStatus": "SUCCEEDED",
        "NextToken": "token-1",
    }

    with patch(
        "src.documents.textract_client.time.monotonic",
        side_effect=[0, 2],
    ):
        with pytest.raises(TextractTimeoutError):
            service.fetch_results(
                "job-123",
                first_response=response,
                timeout_seconds=1,
            )


def test_aws_permission_error_propagates(
    textract,
    document,
):
    service, client = textract

    client.start_document_analysis.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException"}},
        "StartDocumentAnalysis",
    )

    with pytest.raises(ClientError):
        service.start_analysis(document)


def test_analyze_document(textract, document):
    service, client = textract

    client.start_document_analysis.return_value = {
        "JobId": "job-123",
    }

    response = {
        "JobStatus": "SUCCEEDED",
        "Blocks": [{"Id": "block-1"}],
    }

    client.get_document_analysis.return_value = response

    results = service.analyze_document(document)

    assert results == [response]

    client.start_document_analysis.assert_called_once()
    client.get_document_analysis.assert_called_once()


@pytest.mark.parametrize(
    "timeout,interval",
    [(0, 3), (300, 0)],
)
def test_analyze_rejects_invalid_parameters(
    textract,
    document,
    timeout,
    interval,
):
    service, client = textract

    with pytest.raises(ValueError):
        service.analyze_document(
            document,
            timeout_seconds=timeout,
            poll_interval_seconds=interval,
        )

    client.start_document_analysis.assert_not_called()
