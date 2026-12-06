from uuid import uuid4

import pytest

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus
from src.core.config import get_settings
from src.ingestion.repository import (
    ClaimConflictError,
    ClaimRepository,
    ClaimStateError,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


@pytest.fixture
def repository():
    return ClaimRepository()


@pytest.fixture
def submission(repository):
    settings = get_settings()
    claim_id = f"REPO-TEST-{uuid4().hex}"
    prefix = f"claims/{claim_id}"

    manifest = ClaimManifest(
        claim_id=claim_id,
        claimant_id="TEST-CUSTOMER",
        document=S3ObjectReference(
            bucket=settings.claims_bucket,
            key=f"{prefix}/documents/claim.pdf",
            version_id="test-document-version",
        ),
        images=[
            S3ObjectReference(
                bucket=settings.claims_bucket,
                key=f"{prefix}/images/damage.jpg",
                version_id="test-image-version",
            )
        ],
    )

    reference = S3ObjectReference(
        bucket=settings.claims_bucket,
        key=f"{prefix}/manifest.json",
        version_id="test-manifest-version",
    )

    try:
        yield manifest, reference
    finally:
        repository.table.delete_item(
            Key={"claim_id": claim_id},
        )


def test_real_claim_registration(repository, submission):
    manifest, reference = submission

    result = repository.register_claim(manifest, reference)

    assert result.created is True
    assert result.item["claim_id"] == manifest.claim_id
    assert result.item["status"] == ClaimStatus.SUBMITTED.value
    assert result.item["execution_name"] == f"claim-{manifest.claim_id}"

    persisted = repository.get_claim(manifest.claim_id)

    assert persisted == result.item

    print("\nClaim registered:", manifest.claim_id)
    print("Status:", persisted["status"])


def test_real_duplicate_registration(repository, submission):
    manifest, reference = submission

    first = repository.register_claim(manifest, reference)
    second = repository.register_claim(manifest, reference)

    assert first.created is True
    assert second.created is False
    assert first.item == second.item

    print("\nDuplicate registration prevented")


def test_real_manifest_conflict(repository, submission):
    manifest, reference = submission

    first = repository.register_claim(manifest, reference)

    conflicting_reference = reference.model_copy(
        update={"version_id": "different-manifest-version"}
    )

    with pytest.raises(ClaimConflictError):
        repository.register_claim(
            manifest,
            conflicting_reference,
        )

    assert repository.get_claim(manifest.claim_id) == first.item

    print("\nConflicting manifest rejected")


def test_real_processing_transition(repository, submission):
    manifest, reference = submission

    repository.register_claim(manifest, reference)

    execution_arn = (
        "arn:aws:states:us-east-1:123456789012:"
        f"execution:test-workflow:claim-{manifest.claim_id}"
    )

    updated = repository.mark_processing(
        manifest.claim_id,
        reference,
        execution_arn,
    )

    assert updated["status"] == ClaimStatus.PROCESSING.value
    assert updated["execution_arn"] == execution_arn
    assert repository.get_claim(manifest.claim_id) == updated

    print("\nClaim transitioned to PROCESSING")


def test_real_duplicate_processing_transition(repository, submission):
    manifest, reference = submission

    repository.register_claim(manifest, reference)

    execution_arn = (
        "arn:aws:states:us-east-1:123456789012:"
        f"execution:test-workflow:claim-{manifest.claim_id}"
    )

    first = repository.mark_processing(
        manifest.claim_id,
        reference,
        execution_arn,
    )

    second = repository.mark_processing(
        manifest.claim_id,
        reference,
        execution_arn,
    )

    assert first == second

    print("\nRepeated processing transition is idempotent")


def test_real_conflicting_execution(repository, submission):
    manifest, reference = submission

    repository.register_claim(manifest, reference)

    first = repository.mark_processing(
        manifest.claim_id,
        reference,
        "test-execution-one",
    )

    with pytest.raises(ClaimStateError):
        repository.mark_processing(
            manifest.claim_id,
            reference,
            "test-execution-two",
        )

    assert repository.get_claim(manifest.claim_id) == first

    print("\nConflicting execution rejected")


def test_real_missing_claim(repository):
    claim_id = f"REPO-MISSING-{uuid4().hex}"

    assert repository.get_claim(claim_id) is None

    print("\nNonexistent claim correctly handled")
