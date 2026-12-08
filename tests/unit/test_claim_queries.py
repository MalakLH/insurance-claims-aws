import json
from unittest.mock import Mock, patch

import pytest

from src.submission.queries import (
    ClaimNotFoundError,
    ClaimQueryService,
)

CLAIM_ID = "CLM-TEST-001"


@pytest.fixture
def repository():
    repository = Mock()

    repository.get_claim.return_value = {
        "claim_id": CLAIM_ID,
        "claimant_id": "CUSTOMER-001",
        "status": "processing",
    }

    return repository


@pytest.fixture
def storage():
    storage = Mock()
    storage.bucket = "test-bucket"

    storage.download_json.return_value = {
        "claim_id": CLAIM_ID,
        "status": "success",
    }

    return storage


@pytest.fixture
def reference():
    return {
        "bucket": "test-bucket",
        "key": f"claims/{CLAIM_ID}/results/document.json",
        "version_id": "version-001",
    }


def test_get_claim(repository, storage):
    service = ClaimQueryService(repository, storage)

    result = service.get_claim(CLAIM_ID)

    assert result["claim_id"] == CLAIM_ID
    assert result["status"] == "processing"

    repository.get_claim.assert_called_once_with(CLAIM_ID)


def test_missing_claim(repository, storage):
    repository.get_claim.return_value = None

    service = ClaimQueryService(repository, storage)

    with pytest.raises(ClaimNotFoundError):
        service.get_claim(CLAIM_ID)


def test_results_not_yet_available(repository, storage):
    service = ClaimQueryService(repository, storage)

    result = service.get_results(CLAIM_ID)

    assert result["document"] is None
    assert result["vision"] is None
    assert result["scoring"] is None
    assert result["decision"] is None
    assert result["feedback"] is None

    storage.download_json.assert_not_called()


def test_persisted_document_result(
    repository,
    storage,
    reference,
):
    repository.get_claim.return_value["document_result_reference"] = reference

    service = ClaimQueryService(repository, storage)

    result = service.get_results(CLAIM_ID)

    assert result["document"]["claim_id"] == CLAIM_ID
    assert result["document"]["status"] == "success"


def test_wrong_result_bucket(
    repository,
    storage,
    reference,
):
    reference["bucket"] = "other-bucket"

    repository.get_claim.return_value["document_result_reference"] = reference

    service = ClaimQueryService(repository, storage)

    with pytest.raises(ValueError, match="bucket"):
        service.get_results(CLAIM_ID)

    storage.download_json.assert_not_called()


def test_wrong_result_prefix(
    repository,
    storage,
    reference,
):
    reference["key"] = "claims/OTHER/results/document.json"

    repository.get_claim.return_value["document_result_reference"] = reference

    service = ClaimQueryService(repository, storage)

    with pytest.raises(ValueError, match="key"):
        service.get_results(CLAIM_ID)


@pytest.mark.parametrize("version_id", [None, "null"])
def test_unversioned_result(
    repository,
    storage,
    reference,
    version_id,
):
    reference["version_id"] = version_id

    repository.get_claim.return_value["document_result_reference"] = reference

    service = ClaimQueryService(repository, storage)

    with pytest.raises(ValueError, match="versioned"):
        service.get_results(CLAIM_ID)


def test_result_claim_mismatch(
    repository,
    storage,
    reference,
):
    repository.get_claim.return_value["document_result_reference"] = reference

    storage.download_json.return_value = {
        "claim_id": "OTHER",
    }

    service = ClaimQueryService(repository, storage)

    with pytest.raises(ValueError, match="claim ID"):
        service.get_results(CLAIM_ID)


def test_running_workflow(repository, storage):
    repository.get_claim.return_value["execution_arn"] = "test-execution"

    client = Mock()
    client.describe_execution.return_value = {
        "status": "RUNNING",
    }

    with patch(
        "src.submission.queries.get_aws_client",
        return_value=client,
    ):
        result = ClaimQueryService(
            repository,
            storage,
        ).get_results(CLAIM_ID)

    assert result["workflow_status"] == "RUNNING"
    assert result["document"] is None


def test_document_workflow_compatibility(
    repository,
    storage,
    reference,
):
    repository.get_claim.return_value["execution_arn"] = "test-execution"

    client = Mock()

    client.describe_execution.return_value = {
        "status": "SUCCEEDED",
        "output": json.dumps(
            {
                "claim_id": CLAIM_ID,
                "result_reference": reference,
            }
        ),
    }

    with patch(
        "src.submission.queries.get_aws_client",
        return_value=client,
    ):
        result = ClaimQueryService(
            repository,
            storage,
        ).get_results(CLAIM_ID)

    assert result["workflow_status"] == "SUCCEEDED"
    assert result["document"]["claim_id"] == CLAIM_ID
    assert result["vision"] is None


def test_list_claims(repository, storage):
    repository.table.scan.return_value = {
        "Items": [
            repository.get_claim.return_value,
        ],
        "Count": 1,
    }

    service = ClaimQueryService(repository, storage)

    result = service.list_claims(limit=10)

    assert result["count"] == 1
    assert len(result["claims"]) == 1
    assert result["next_key"] is None

    repository.table.scan.assert_called_once_with(Limit=10)


def test_list_claims_pagination(repository, storage):
    cursor = {"claim_id": CLAIM_ID}

    repository.table.scan.return_value = {
        "Items": [],
        "Count": 0,
        "LastEvaluatedKey": cursor,
    }

    service = ClaimQueryService(repository, storage)

    result = service.list_claims(
        limit=10,
        exclusive_start_key=cursor,
    )

    assert result["next_key"] == cursor

    repository.table.scan.assert_called_once_with(
        Limit=10,
        ExclusiveStartKey=cursor,
    )


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_invalid_list_limit(repository, storage, limit):
    service = ClaimQueryService(repository, storage)

    with pytest.raises(ValueError):
        service.list_claims(limit=limit)

    repository.table.scan.assert_not_called()
