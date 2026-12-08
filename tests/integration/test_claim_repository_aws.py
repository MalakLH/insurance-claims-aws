from uuid import uuid4

import pytest

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.decision import ClaimDecision
from src.contracts.enums import (
    ClaimStatus,
    DecisionReason,
    ReviewOutcome,
    RoutingDecision,
)
from src.contracts.feedback import ReviewFeedback
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.ingestion.repository import (
    ClaimConflictError,
    ClaimRepository,
    ClaimStateError,
)
from src.review.service import ReviewService, build_feedback_key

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


@pytest.fixture
def processing_claim(repository, submission):
    manifest, reference = submission

    repository.register_claim(manifest, reference)

    execution_arn = (
        "arn:aws:states:us-east-1:123456789012:"
        f"execution:test-workflow:claim-{manifest.claim_id}"
    )

    repository.mark_processing(
        manifest.claim_id,
        reference,
        execution_arn,
    )

    return manifest.claim_id, execution_arn


def result_reference(claim_id, filename):
    return S3ObjectReference(
        bucket=get_settings().claims_bucket,
        key=f"claims/{claim_id}/results/{filename}",
        version_id=f"test-version-{filename}",
    )


def make_fast_track_decision(claim_id):
    return ClaimDecision(
        claim_id=claim_id,
        decision=RoutingDecision.FAST_TRACK,
        reasons=[DecisionReason.LOW_RISK],
        explanation="All checks passed",
        fraud_score=0.10,
        severity_score=0.20,
        document_confidence=0.95,
        vision_confidence=0.90,
    )


def make_review_decision(claim_id):
    return ClaimDecision(
        claim_id=claim_id,
        decision=RoutingDecision.HUMAN_REVIEW,
        reasons=[DecisionReason.HIGH_FRAUD_RISK],
        explanation="Fraud score requires investigation",
        fraud_score=0.80,
    )


def complete_fast_track(repository, decision, execution_arn):
    claim_id = decision.claim_id

    return repository.complete_processing(
        decision=decision,
        execution_arn=execution_arn,
        decision_reference=result_reference(claim_id, "decision.json"),
        document_reference=result_reference(claim_id, "document.json"),
        vision_reference=result_reference(claim_id, "vision.json"),
        scoring_reference=result_reference(claim_id, "scoring.json"),
    )


def test_real_fast_track(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    decision = make_fast_track_decision(claim_id)

    updated = complete_fast_track(
        repository,
        decision,
        execution_arn,
    )

    assert updated["status"] == ClaimStatus.FAST_TRACKED.value
    assert updated["decision"] == "fast_track"
    assert updated["decision_reasons"] == ["low_risk"]
    assert updated["document_result_reference"]
    assert updated["vision_result_reference"]
    assert updated["scoring_result_reference"]
    assert repository.get_claim(claim_id) == updated


def test_real_fast_track_retry(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    decision = make_fast_track_decision(claim_id)

    first = complete_fast_track(repository, decision, execution_arn)

    second = complete_fast_track(repository, decision, execution_arn)

    assert first == second


def test_real_fast_track_requires_results(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    with pytest.raises(
        ValueError,
        match="requires all processing results",
    ):
        repository.complete_processing(
            decision=make_fast_track_decision(claim_id),
            execution_arn=execution_arn,
            decision_reference=result_reference(claim_id, "decision.json"),
        )

    assert repository.get_claim(claim_id)["status"] == ClaimStatus.PROCESSING.value


def test_real_pending_review(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    updated = repository.complete_processing(
        decision=make_review_decision(claim_id),
        execution_arn=execution_arn,
        decision_reference=result_reference(claim_id, "decision.json"),
    )

    assert updated["status"] == ClaimStatus.PENDING_REVIEW.value
    assert updated["decision"] == "human_review"
    assert updated["decision_reasons"] == ["high_fraud_risk"]


def test_real_conflicting_decision(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    first = complete_fast_track(
        repository,
        make_fast_track_decision(claim_id),
        execution_arn,
    )

    with pytest.raises(ClaimStateError):
        repository.complete_processing(
            decision=make_review_decision(claim_id),
            execution_arn=execution_arn,
            decision_reference=result_reference(claim_id, "decision.json"),
        )

    assert repository.get_claim(claim_id) == first


def test_real_review_completion(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    repository.complete_processing(
        decision=make_review_decision(claim_id),
        execution_arn=execution_arn,
        decision_reference=result_reference(claim_id, "decision.json"),
    )

    feedback = ReviewFeedback(
        claim_id=claim_id,
        reviewer_id="ADJUSTER-001",
        outcome=ReviewOutcome.APPROVED,
        approved_amount=450.0,
        confirmed_fraud=False,
        comments="Evidence manually verified",
    )

    reference = result_reference(claim_id, "feedback.json")

    first = repository.complete_review(
        feedback,
        reference,
    )

    assert first["status"] == ClaimStatus.REVIEWED.value
    assert first["review_outcome"] == "approved"
    assert first["reviewer_id"] == "ADJUSTER-001"

    second = repository.complete_review(
        feedback,
        reference,
    )

    assert first == second


def test_real_conflicting_review(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    repository.complete_processing(
        decision=make_review_decision(claim_id),
        execution_arn=execution_arn,
        decision_reference=result_reference(claim_id, "decision.json"),
    )

    first = repository.complete_review(
        ReviewFeedback(
            claim_id=claim_id,
            reviewer_id="ADJUSTER-001",
            outcome=ReviewOutcome.APPROVED,
            comments="Approved after inspection",
        ),
        result_reference(claim_id, "feedback-one.json"),
    )

    with pytest.raises(ClaimStateError):
        repository.complete_review(
            ReviewFeedback(
                claim_id=claim_id,
                reviewer_id="ADJUSTER-002",
                outcome=ReviewOutcome.REJECTED,
                comments="Conflicting decision",
            ),
            result_reference(claim_id, "feedback-two.json"),
        )

    assert repository.get_claim(claim_id) == first


def test_real_invalid_review_transition(repository, processing_claim):
    claim_id, _ = processing_claim

    with pytest.raises(ClaimStateError):
        repository.complete_review(
            ReviewFeedback(
                claim_id=claim_id,
                reviewer_id="ADJUSTER-001",
                outcome=ReviewOutcome.APPROVED,
                comments="Premature review",
            ),
            result_reference(claim_id, "feedback.json"),
        )


def test_real_failure_transition(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    first = repository.mark_failed(
        claim_id,
        execution_arn,
        "WORKFLOW_TIMEOUT",
        "Processing timed out",
    )

    assert first["status"] == ClaimStatus.FAILED.value
    assert first["error_code"] == "WORKFLOW_TIMEOUT"

    second = repository.mark_failed(
        claim_id,
        execution_arn,
        "WORKFLOW_TIMEOUT",
        "Processing timed out",
    )

    assert first == second


def test_real_cannot_fail_completed_claim(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    first = complete_fast_track(
        repository,
        make_fast_track_decision(claim_id),
        execution_arn,
    )

    with pytest.raises(ClaimStateError):
        repository.mark_failed(
            claim_id,
            execution_arn,
            "LATE_ERROR",
            "Unexpected delayed failure",
        )

    assert repository.get_claim(claim_id) == first


def test_real_wrong_execution_cannot_complete(repository, processing_claim):
    claim_id, _ = processing_claim

    with pytest.raises(
        ClaimStateError,
        match="Execution conflict",
    ):
        complete_fast_track(
            repository,
            make_fast_track_decision(claim_id),
            "wrong-execution",
        )

    assert repository.get_claim(claim_id)["status"] == ClaimStatus.PROCESSING.value


@pytest.fixture
def review_service(repository, processing_claim):
    claim_id, execution_arn = processing_claim

    repository.complete_processing(
        decision=make_review_decision(claim_id),
        execution_arn=execution_arn,
        decision_reference=result_reference(claim_id, "decision.json"),
    )

    storage = S3Storage()

    service = ReviewService(
        repository=repository,
        storage=storage,
    )

    try:
        yield service, claim_id

    finally:
        # Delete only feedback versions belonging to this test.
        paginator = storage.client.get_paginator("list_object_versions")

        for page in paginator.paginate(
            Bucket=storage.bucket,
            Prefix=f"claims/{claim_id}/feedback/",
        ):
            for item in page.get("Versions", []):
                storage.client.delete_object(
                    Bucket=storage.bucket,
                    Key=item["Key"],
                    VersionId=item["VersionId"],
                )


def make_feedback(claim_id):
    return ReviewFeedback(
        claim_id=claim_id,
        reviewer_id="ADJUSTER-001",
        outcome=ReviewOutcome.APPROVED,
        approved_amount=450.0,
        confirmed_fraud=False,
        corrected_severity_score=0.25,
        comments="Vehicle damage manually verified",
    )


def test_real_review_service(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    updated = service.submit_review(feedback)

    assert updated["status"] == "reviewed"
    assert updated["review_outcome"] == "approved"
    assert updated["feedback_id"] == feedback.feedback_id

    reference = S3ObjectReference.model_validate(updated["feedback_reference"])

    assert reference.version_id
    assert service.storage.object_exists(reference)

    stored = service.storage.download_json(reference)

    assert stored == feedback.model_dump(mode="json")

    retrieved = service.get_feedback(claim_id)

    assert retrieved == feedback

    print("\nHuman review successfully persisted")
    print("Claim:", claim_id)
    print("Outcome:", updated["review_outcome"])
    print("Feedback:", reference.uri)
    print("Version:", reference.version_id)


def test_real_review_service_retry(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    first = service.submit_review(feedback)
    second = service.submit_review(feedback)

    assert first == second

    response = service.storage.client.list_object_versions(
        Bucket=service.storage.bucket,
        Prefix=build_feedback_key(feedback),
    )

    assert len(response.get("Versions", [])) == 1

    print("\nReview retry did not duplicate feedback")


def test_real_feedback_recovery(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    # Simulate a successful S3 write before the database
    # transition was committed.
    original_reference = service._store_feedback(feedback)

    claim = service.repository.get_claim(claim_id)

    assert claim["status"] == "pending_review"

    updated = service.submit_review(feedback)

    recovered_reference = S3ObjectReference.model_validate(
        updated["feedback_reference"]
    )

    assert recovered_reference == original_reference
    assert updated["status"] == "reviewed"

    response = service.storage.client.list_object_versions(
        Bucket=service.storage.bucket,
        Prefix=build_feedback_key(feedback),
    )

    assert len(response.get("Versions", [])) == 1

    print("\nRecovered feedback after partial persistence")


def test_real_conflicting_feedback(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    first = service.submit_review(feedback)

    conflicting = make_feedback(claim_id)

    conflicting.reviewer_id = "ADJUSTER-002"

    with pytest.raises(
        ClaimStateError,
        match="already been reviewed",
    ):
        service.submit_review(conflicting)

    assert service.repository.get_claim(claim_id) == first


def test_real_modified_feedback_retry(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    first = service.submit_review(feedback)

    feedback.comments = "Modified review comments"

    with pytest.raises(
        ClaimStateError,
        match="different content",
    ):
        service.submit_review(feedback)

    assert service.repository.get_claim(claim_id) == first


def test_real_uncommitted_feedback_conflict(review_service):
    service, claim_id = review_service

    feedback = make_feedback(claim_id)

    service._store_feedback(feedback)

    feedback.comments = "Conflicting feedback content"

    with pytest.raises(
        ClaimStateError,
        match="different content",
    ):
        service.submit_review(feedback)

    claim = service.repository.get_claim(claim_id)

    assert claim["status"] == "pending_review"


def test_real_feedback_not_yet_available(review_service):
    service, claim_id = review_service

    assert service.get_feedback(claim_id) is None


def test_real_review_service_invalid_state(repository, processing_claim):
    claim_id, _ = processing_claim

    service = ReviewService(repository=repository)

    feedback = make_feedback(claim_id)

    with pytest.raises(
        ClaimStateError,
        match="not awaiting human review",
    ):
        service.submit_review(feedback)

    reference = S3ObjectReference(
        bucket=service.storage.bucket,
        key=build_feedback_key(feedback),
    )

    assert not service.storage.object_exists(reference)
