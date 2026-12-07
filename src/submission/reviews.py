from typing import Any

from src.contracts.feedback import ReviewFeedback
from src.review.service import ReviewService


class ReviewOperations:
    """Expose existing review operations to the submission API."""

    def __init__(
        self,
        service: ReviewService | None = None,
    ) -> None:
        self.service = service if service is not None else ReviewService()

    def submit_review(
        self,
        claim_id: str,
        feedback: ReviewFeedback,
    ) -> dict[str, Any]:
        if feedback.claim_id != claim_id:
            raise ValueError("Review claim ID mismatch")

        return self.service.submit_review(feedback)

    def get_feedback(
        self,
        claim_id: str,
    ) -> dict[str, Any] | None:
        feedback = self.service.get_feedback(claim_id)

        if feedback is None:
            return None

        return feedback.model_dump(mode="json")
