from enum import StrEnum


class ClaimStatus(StrEnum):
    SUBMITTED = "submitted"
    PROCESSING = "processing"
    FAST_TRACKED = "fast_tracked"
    PENDING_REVIEW = "pending_review"
    REVIEWED = "reviewed"
    FAILED = "failed"


class RoutingDecision(StrEnum):
    FAST_TRACK = "fast_track"
    HUMAN_REVIEW = "human_review"


class ReviewOutcome(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_INFORMATION = "needs_information"


class DamageType(StrEnum):
    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    GLASS_SHATTER = "glass_shatter"
    LAMP_BROKEN = "lamp_broken"
    TIRE_FLAT = "tire_flat"


class ProcessingStatus(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class SeverityLevel(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class DecisionReason(StrEnum):
    LOW_RISK = "low_risk"
    HIGH_FRAUD_RISK = "high_fraud_risk"
    HIGH_SEVERITY = "high_severity"
    LOW_DOCUMENT_CONFIDENCE = "low_document_confidence"
    LOW_VISION_CONFIDENCE = "low_vision_confidence"
    MISSING_REQUIRED_FIELDS = "missing_required_fields"
    DUPLICATE_IMAGE = "duplicate_image"
    PROCESSING_FAILURE = "processing_failure"
    INCOMPLETE_SCORING = "incomplete_scoring"
    INCONSISTENT_INFORMATION = "inconsistent_information"
