from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from src.contracts.enums import ClaimStatus
from src.ingestion.repository import (
    ClaimRepository,
    ClaimStateError,
)

CLAIM_ID = "CLM-TEST-001"
EXECUTION_ARN = "test-execution"


@pytest.fixture
def repository():
    repo = ClaimRepository.__new__(ClaimRepository)
    repo.table = Mock()
    return repo


def conditional_error():
    return ClientError(
        {
            "Error": {
                "Code": "ConditionalCheckFailedException",
                "Message": "Condition failed",
            }
        },
        "UpdateItem",
    )


def test_valid_transition(repository):
    expected = {
        "claim_id": CLAIM_ID,
        "status": "failed",
        "error_code": "TIMEOUT",
    }

    repository.table.update_item.return_value = {"Attributes": expected}

    result = repository._transition(
        claim_id=CLAIM_ID,
        expected_status=ClaimStatus.PROCESSING,
        target_status=ClaimStatus.FAILED,
        attributes={"error_code": "TIMEOUT"},
        execution_arn=EXECUTION_ARN,
    )

    assert result == expected

    arguments = repository.table.update_item.call_args.kwargs

    assert "#status = :expected" in arguments["ConditionExpression"]

    assert "execution_arn = :execution_arn" in arguments["ConditionExpression"]


def test_identical_retry(repository):
    existing = {
        "claim_id": CLAIM_ID,
        "status": "failed",
        "execution_arn": EXECUTION_ARN,
        "error_code": "TIMEOUT",
    }

    repository.table.update_item.side_effect = conditional_error()
    repository.table.get_item.return_value = {"Item": existing}

    result = repository._transition(
        claim_id=CLAIM_ID,
        expected_status=ClaimStatus.PROCESSING,
        target_status=ClaimStatus.FAILED,
        attributes={"error_code": "TIMEOUT"},
        execution_arn=EXECUTION_ARN,
    )

    assert result == existing


def test_conflicting_retry(repository):
    repository.table.update_item.side_effect = conditional_error()

    repository.table.get_item.return_value = {
        "Item": {
            "claim_id": CLAIM_ID,
            "status": "failed",
            "execution_arn": EXECUTION_ARN,
            "error_code": "OTHER_ERROR",
        }
    }

    with pytest.raises(ClaimStateError):
        repository._transition(
            claim_id=CLAIM_ID,
            expected_status=ClaimStatus.PROCESSING,
            target_status=ClaimStatus.FAILED,
            attributes={"error_code": "TIMEOUT"},
            execution_arn=EXECUTION_ARN,
        )


def test_missing_claim(repository):
    repository.table.update_item.side_effect = conditional_error()
    repository.table.get_item.return_value = {}

    with pytest.raises(
        ClaimStateError,
        match="not registered",
    ):
        repository.mark_failed(
            CLAIM_ID,
            EXECUTION_ARN,
            "TIMEOUT",
            "Processing timed out",
        )


def test_wrong_execution(repository):
    repository.table.update_item.side_effect = conditional_error()

    repository.table.get_item.return_value = {
        "Item": {
            "claim_id": CLAIM_ID,
            "status": "processing",
            "execution_arn": "different-execution",
        }
    }

    with pytest.raises(
        ClaimStateError,
        match="Execution conflict",
    ):
        repository.mark_failed(
            CLAIM_ID,
            EXECUTION_ARN,
            "TIMEOUT",
            "Processing timed out",
        )


def test_aws_errors_propagate(repository):
    repository.table.update_item.side_effect = ClientError(
        {
            "Error": {
                "Code": "AccessDeniedException",
                "Message": "Access denied",
            }
        },
        "UpdateItem",
    )

    with pytest.raises(ClientError):
        repository.mark_failed(
            CLAIM_ID,
            EXECUTION_ARN,
            "TIMEOUT",
            "Processing timed out",
        )


@pytest.mark.parametrize(
    "code,message",
    [
        ("", "Processing failed"),
        ("TIMEOUT", ""),
    ],
)
def test_invalid_failure_information(repository, code, message):
    with pytest.raises(ValueError):
        repository.mark_failed(
            CLAIM_ID,
            EXECUTION_ARN,
            code,
            message,
        )

    repository.table.update_item.assert_not_called()
