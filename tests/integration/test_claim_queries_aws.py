import os
from uuid import uuid4

import pytest

from src.submission.queries import (
    ClaimNotFoundError,
    ClaimQueryService,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


@pytest.fixture
def service():
    return ClaimQueryService()


@pytest.fixture
def existing_claim_id():
    claim_id = os.getenv("QUERY_TEST_CLAIM_ID")

    if not claim_id:
        pytest.skip("QUERY_TEST_CLAIM_ID is not configured")

    return claim_id


def test_real_claim_status(service, existing_claim_id):
    claim = service.get_claim(existing_claim_id)

    assert claim["claim_id"] == existing_claim_id
    assert claim["execution_arn"]
    assert claim["manifest_version_id"]

    print("\nClaim:", claim["claim_id"])
    print("Status:", claim["status"])


def test_real_claim_results(service, existing_claim_id):
    results = service.get_results(existing_claim_id)

    assert results["claim_id"] == existing_claim_id
    assert results["workflow_status"] == "SUCCEEDED"

    document = results["document"]

    assert document is not None
    assert document["status"] == "success"

    fields = document["fields"]

    assert fields["policy_number"] == "MOT-2026-00001"
    assert fields["claimant_name"] == "Lucas Miller"
    assert fields["claimed_amount"] == 649.0
    assert fields["currency"] == "EUR"

    assert document["overall_confidence"] >= 0.85

    print("\nWorkflow:", results["workflow_status"])
    print("Document:", document["status"])
    print("Confidence:", document["overall_confidence"])

    print("Vision available:", results["vision"] is not None)
    print("Scoring available:", results["scoring"] is not None)
    print("Decision available:", results["decision"] is not None)


def test_real_missing_claim(service):
    claim_id = f"MISSING-{uuid4().hex}"

    with pytest.raises(ClaimNotFoundError):
        service.get_claim(claim_id)


def test_real_list_claims(service):
    result = service.list_claims(limit=10)

    assert isinstance(result["claims"], list)
    assert result["count"] == len(result["claims"])
    assert result["count"] <= 10

    for claim in result["claims"]:
        assert "claim_id" in claim
        assert "status" in claim

    print("\nClaims retrieved:", result["count"])
    print("More pages:", result["next_key"] is not None)
