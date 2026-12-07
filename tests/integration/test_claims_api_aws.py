import os
from uuid import uuid4

import pytest

from src.submission.client import (
    ClaimsApiClient,
    ClaimsApiError,
)
from src.submission.schemas import CreateUploadsRequest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


@pytest.fixture
def client():
    return ClaimsApiClient()


@pytest.fixture
def existing_claim_id():
    claim_id = os.getenv("QUERY_TEST_CLAIM_ID")

    if not claim_id:
        pytest.skip("QUERY_TEST_CLAIM_ID is not configured")

    return claim_id


def test_authenticated_list_claims(client):
    result = client.list_claims(limit=10)

    assert isinstance(result["claims"], list)
    assert result["count"] == len(result["claims"])
    assert result["count"] <= 10

    print("\nClaims retrieved:", result["count"])


def test_authenticated_claim_status(
    client,
    existing_claim_id,
):
    result = client.get_claim(existing_claim_id)

    assert result["claim_id"] == existing_claim_id
    assert result["status"] == "processing"

    assert "execution_arn" not in result
    assert "manifest_bucket" not in result

    print("\nClaim status:", result["status"])


def test_authenticated_claim_results(
    client,
    existing_claim_id,
):
    result = client.get_results(existing_claim_id)

    assert result["claim_id"] == existing_claim_id
    assert result["workflow_status"] == "SUCCEEDED"

    document = result["document"]

    assert document["status"] == "success"
    assert document["overall_confidence"] >= 0.85

    assert document["fields"]["policy_number"] == "MOT-2026-00001"

    assert document["fields"]["claimed_amount"] == 649.0

    print("\nWorkflow:", result["workflow_status"])
    print("Document:", document["status"])
    print("Confidence:", document["overall_confidence"])


def test_authenticated_missing_claim(client):
    with pytest.raises(ClaimsApiError) as exc:
        client.get_claim(f"MISSING-{uuid4().hex}")

    assert exc.value.status_code == 404
    assert exc.value.code == "CLAIM_NOT_FOUND"


def test_authenticated_invalid_limit(client):
    with pytest.raises(ClaimsApiError) as exc:
        client.list_claims(limit=101)

    assert exc.value.status_code == 400


def test_authenticated_create_uploads(client):
    request = CreateUploadsRequest.model_validate(
        {
            "claimant_id": "TEST-CUSTOMER",
            "document": {
                "content_type": "application/pdf",
                "size_bytes": 1024,
            },
            "images": [
                {
                    "content_type": "image/jpeg",
                    "size_bytes": 2048,
                }
            ],
        }
    )

    result = client.create_uploads(request)

    assert result["claim_id"].startswith("CLM-")
    assert result["document"]["method"] == "PUT"
    assert result["document"]["url"].startswith("https://")
    assert len(result["images"]) == 1

    print("\nUpload instructions generated successfully")


def test_authenticated_missing_feedback(
    client,
    existing_claim_id,
):
    with pytest.raises(ClaimsApiError) as exc:
        client.get_feedback(existing_claim_id)

    assert exc.value.status_code == 404
    assert exc.value.code == "FEEDBACK_NOT_FOUND"


def test_authenticated_invalid_submission(client):
    claim_id = f"INVALID-{uuid4().hex}"

    with pytest.raises(ClaimsApiError) as exc:
        client._request(
            "POST",
            f"/claims/{claim_id}/submit",
            payload={},
        )

    assert exc.value.status_code == 400
    assert exc.value.code == "VALIDATION_ERROR"
