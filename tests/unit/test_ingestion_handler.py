from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from src.contracts.enums import ClaimStatus
from src.ingestion import handler
from src.ingestion.events import InvalidIngestionEvent
from src.ingestion.manifest import InvalidManifestError
from src.ingestion.repository import (
    ClaimConflictError,
    ClaimStateError,
)
from src.ingestion.service import IngestionResult


@pytest.fixture
def service(monkeypatch):
    instance = Mock()

    monkeypatch.setattr(
        handler,
        "get_ingestion_service",
        lambda: instance,
    )

    return instance


@pytest.fixture
def event():
    return {
        "source": "aws.s3",
        "detail-type": "Object Created",
    }


@pytest.fixture
def context():
    return SimpleNamespace(aws_request_id="test-request-123")


def test_successful_ingestion(service, event, context):
    service.process_event.return_value = IngestionResult(
        claim_id="CLM-00001",
        status=ClaimStatus.PROCESSING.value,
        execution_arn="test-execution-arn",
        registration_created=True,
        execution_reused=False,
    )

    result = handler.lambda_handler(event, context)

    assert result == {
        "claim_id": "CLM-00001",
        "status": ClaimStatus.PROCESSING.value,
        "execution_arn": "test-execution-arn",
        "registration_created": True,
        "execution_reused": False,
    }

    service.process_event.assert_called_once_with(event)


def test_duplicate_ingestion(service, event, context):
    service.process_event.return_value = IngestionResult(
        claim_id="CLM-00001",
        status=ClaimStatus.PROCESSING.value,
        execution_arn="existing-execution-arn",
        registration_created=False,
        execution_reused=True,
    )

    result = handler.lambda_handler(event, context)

    assert result["registration_created"] is False
    assert result["execution_reused"] is True
    assert result["execution_arn"] == "existing-execution-arn"


@pytest.mark.parametrize(
    "error_type",
    [
        InvalidIngestionEvent,
        InvalidManifestError,
        ClaimConflictError,
    ],
)
def test_permanent_submission_errors(
    service,
    event,
    context,
    error_type,
):
    service.process_event.side_effect = error_type("Invalid submission")

    result = handler.lambda_handler(event, context)

    assert result["status"] == "rejected"
    assert result["reason"] == error_type.__name__
    assert result["message"] == "Invalid submission"


def test_aws_failure_propagates(service, event, context):
    service.process_event.side_effect = ClientError(
        {
            "Error": {
                "Code": "ThrottlingException",
                "Message": "Rate exceeded",
            }
        },
        "StartExecution",
    )

    with pytest.raises(ClientError):
        handler.lambda_handler(event, context)


def test_claim_state_error_propagates(
    service,
    event,
    context,
):
    service.process_event.side_effect = ClaimStateError("Unexpected claim state")

    with pytest.raises(ClaimStateError):
        handler.lambda_handler(event, context)


def test_unexpected_error_propagates(
    service,
    event,
    context,
):
    service.process_event.side_effect = RuntimeError("Unexpected failure")

    with pytest.raises(RuntimeError):
        handler.lambda_handler(event, context)


def test_handler_without_lambda_context(service, event):
    service.process_event.return_value = IngestionResult(
        claim_id="CLM-00001",
        status=ClaimStatus.PROCESSING.value,
        execution_arn="test-execution-arn",
        registration_created=True,
        execution_reused=False,
    )

    result = handler.lambda_handler(event, None)

    assert result["claim_id"] == "CLM-00001"


def test_service_is_cached(monkeypatch):
    factory = Mock()

    monkeypatch.setattr(
        handler,
        "IngestionService",
        factory,
    )

    handler.get_ingestion_service.cache_clear()

    try:
        first = handler.get_ingestion_service()
        second = handler.get_ingestion_service()

        assert first is second
        factory.assert_called_once_with()

    finally:
        handler.get_ingestion_service.cache_clear()
