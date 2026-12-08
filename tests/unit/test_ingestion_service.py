import json

import pytest

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.ingestion.service import (
    build_execution_arn,
    build_workflow_input,
)

STATE_MACHINE_ARN = (
    "arn:aws:states:us-east-1:123456789012:"
    "stateMachine:insurance-claims-document-workflow"
)


@pytest.fixture
def manifest():
    return ClaimManifest(
        claim_id="CLM-00001",
        claimant_id="CUSTOMER-001",
        document=S3ObjectReference(
            bucket="test-bucket",
            key="claims/CLM-00001/documents/claim.pdf",
            version_id="document-version",
        ),
        images=[
            S3ObjectReference(
                bucket="test-bucket",
                key="claims/CLM-00001/images/damage.jpg",
                version_id="image-version",
            )
        ],
    )


def test_workflow_input_structure(manifest):
    result = json.loads(build_workflow_input(manifest))

    assert result == {
        "claim_id": manifest.claim_id,
        "document": manifest.document.model_dump(mode="json"),
    }


def test_workflow_input_is_deterministic(manifest):
    first = build_workflow_input(manifest)
    second = build_workflow_input(manifest)

    assert first == second


def test_workflow_input_after_serialization(manifest):
    reconstructed = ClaimManifest.model_validate_json(manifest.model_dump_json())

    assert build_workflow_input(manifest) == build_workflow_input(reconstructed)


def test_workflow_input_preserves_document_version(manifest):
    result = json.loads(build_workflow_input(manifest))

    assert result["document"]["version_id"] == "document-version"


def test_build_execution_arn():
    result = build_execution_arn(
        STATE_MACHINE_ARN,
        "claim-CLM-00001",
    )

    assert result == (
        "arn:aws:states:us-east-1:123456789012:"
        "execution:insurance-claims-document-workflow:"
        "claim-CLM-00001"
    )


@pytest.mark.parametrize(
    "arn",
    [
        "",
        "invalid-arn",
        "arn:aws:s3:::test-bucket",
        ("arn:aws:states:us-east-1:123456789012:execution:test:claim-001"),
        ("arn:aws:states:us-east-1:123456789012:stateMachine:test:1"),
    ],
)
def test_invalid_state_machine_arn(arn):
    with pytest.raises(
        ValueError,
        match="Invalid state machine ARN",
    ):
        build_execution_arn(arn, "claim-001")
