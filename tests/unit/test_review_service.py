import pytest

from src.contracts.enums import ReviewOutcome
from src.contracts.feedback import ReviewFeedback
from src.review.service import build_feedback_key


@pytest.fixture
def feedback():
    return ReviewFeedback(
        claim_id="CLM-TEST-001",
        reviewer_id="ADJUSTER-001",
        outcome=ReviewOutcome.APPROVED,
        approved_amount=450.0,
        confirmed_fraud=False,
        comments="Damage evidence verified",
    )


def test_feedback_key_structure(feedback):
    key = build_feedback_key(feedback)

    assert key.startswith("claims/CLM-TEST-001/feedback/")

    assert key.endswith(".json")


def test_feedback_key_is_deterministic(feedback):
    assert build_feedback_key(feedback) == build_feedback_key(feedback)


def test_different_feedback_ids(feedback):
    other = feedback.model_copy(update={"feedback_id": "different-id"})

    assert build_feedback_key(feedback) != build_feedback_key(other)


def test_feedback_key_is_safe(feedback):
    feedback.feedback_id = "../../unsafe/path"

    key = build_feedback_key(feedback)

    assert ".." not in key
    assert key.count("/") == 3


def test_feedback_serialization_roundtrip(feedback):
    payload = feedback.model_dump(mode="json")

    restored = ReviewFeedback.model_validate(payload)

    assert restored == feedback


def test_rejection_is_not_confirmation_of_fraud():
    feedback = ReviewFeedback(
        claim_id="CLM-TEST-001",
        reviewer_id="ADJUSTER-001",
        outcome=ReviewOutcome.REJECTED,
        comments="Insufficient supporting evidence",
    )

    assert feedback.confirmed_fraud is None
    assert feedback.approved_amount is None
