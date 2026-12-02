import pytest
from pydantic import TypeAdapter, ValidationError

from src.contracts.common import (
    ConfidenceScore,
    S3ObjectReference,
)
from src.contracts.enums import ClaimStatus, RoutingDecision


def test_s3_reference_uri():
    reference = S3ObjectReference(
        bucket="claims-test-bucket",
        key="claims/CLM-001/claim.pdf",
    )

    assert reference.uri == ("s3://claims-test-bucket/claims/CLM-001/claim.pdf")


def test_s3_reference_rejects_empty_bucket():
    with pytest.raises(ValidationError):
        S3ObjectReference(
            bucket="",
            key="claim.pdf",
        )


def test_s3_reference_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        S3ObjectReference(
            bucket="claims-test-bucket",
            key="claim.pdf",
            unexpected_field="invalid",
        )


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_valid_confidence_score(value):
    adapter = TypeAdapter(ConfidenceScore)

    assert adapter.validate_python(value) == value


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_confidence_score(value):
    adapter = TypeAdapter(ConfidenceScore)

    with pytest.raises(ValidationError):
        adapter.validate_python(value)


def test_claim_status_serialization():
    assert ClaimStatus.SUBMITTED.value == "submitted"


def test_routing_decision_serialization():
    assert RoutingDecision.HUMAN_REVIEW.value == "human_review"
