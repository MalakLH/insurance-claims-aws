"""
Unified scoring service combining severity and fraud assessment.

This module provides the top-level score_claim() function that orchestrates
both visual severity scoring and fraud probability scoring, handling partial
failures gracefully and returning a complete ScoringResult that conforms to
the contract schema.

The scoring service bridges the gap between individual scoring modules
(severity.py, fraud.py) and downstream routing/review systems, providing:
- Unified error handling and status reporting
- Processing time measurement
- Warning collection for debugging
- Stub for future duplicate image detection
"""

import logging
import time

from src.contracts.document import NormalizedClaimFields
from src.contracts.enums import ProcessingStatus
from src.contracts.scoring import FraudResult, ScoringResult, SeverityResult
from src.contracts.vision import VisionResult
from src.scoring import fraud, severity

logger = logging.getLogger(__name__)


def score_claim(
    normalized_fields: NormalizedClaimFields,
    vision_result: VisionResult,
    claim_id: str,
) -> ScoringResult:
    """
    Score a claim for both severity and fraud probability.

    This is the main entry point for the unified scoring service. It orchestrates:
    1. Visual severity assessment (overlap-aware damage scoring)
    2. Fraud probability assessment (multimodal XGBoost + SHAP explanations)
    3. Error handling and partial result collection
    4. Status determination and performance measurement

    The service aims for resilience: if one scoring module fails, it still
    returns partial results rather than failing completely. This allows
    downstream systems to make routing decisions based on available information.

    Processing Flow:
    1. Record start time for performance measurement
    2. Call severity.score_visual_severity(vision_result)
    3. Call fraud.score_fraud(normalized_fields, vision_result)
    4. Determine overall status (SUCCESS/PARTIAL/FAILED)
    5. Package results with warnings and processing time

    Status Logic:
    - SUCCESS: Both severity and fraud scoring completed successfully
    - PARTIAL: One module succeeded, one failed
    - FAILED: Both modules failed catastrophically

    Args:
        normalized_fields: Extracted claim metadata from document processing
        vision_result: YOLO damage detection results
        claim_id: Unique claim identifier for tracking

    Returns:
        ScoringResult with:
        - status: SUCCESS/PARTIAL/FAILED
        - severity: SeverityResult or None if severity scoring failed
        - fraud: FraudResult or None if fraud scoring failed
        - duplicate_image_detected: None (stub for future perceptual hashing)
        - warnings: List of error messages from failed modules
        - processing_time_ms: Total time for scoring operation

    Note:
        - If vision_result has no images/detections, severity will be LOW (not an error)
        - Fraud scoring still runs even with zero visual features
        - All exceptions are caught and logged; failures are non-fatal
    """
    logger.info(f"Starting unified scoring for claim {claim_id}")
    start_time = time.time()

    severity_result: SeverityResult | None = None
    fraud_result: FraudResult | None = None
    warnings_list: list[str] = []

    # Attempt severity scoring
    try:
        severity_result = severity.score_visual_severity(vision_result)
        logger.debug(
            f"Severity scoring succeeded: "
            f"score={severity_result.score:.3f}, "
            f"level={severity_result.level}"
        )
    except Exception as e:
        logger.warning(f"Severity scoring failed for claim {claim_id}: {e}")
        warnings_list.append(f"Severity scoring error: {str(e)}")
        severity_result = None

    # Attempt fraud scoring
    try:
        fraud_result = fraud.score_fraud(normalized_fields, vision_result)
        logger.debug(
            f"Fraud scoring succeeded: "
            f"score={fraud_result.score:.3f}, "
            f"confidence={fraud_result.confidence:.3f}"
        )
    except Exception as e:
        logger.warning(f"Fraud scoring failed for claim {claim_id}: {e}")
        warnings_list.append(f"Fraud scoring error: {str(e)}")
        fraud_result = None

    # Determine overall processing status
    if severity_result is not None and fraud_result is not None:
        status = ProcessingStatus.SUCCESS
    elif severity_result is not None or fraud_result is not None:
        status = ProcessingStatus.PARTIAL
    else:
        status = ProcessingStatus.FAILED

    # Calculate processing time
    processing_time_ms = int((time.time() - start_time) * 1000)

    # Duplicate image detection stub (future work: perceptual hashing)
    duplicate_image_detected = None

    logger.info(
        f"Scoring complete for claim {claim_id}: "
        f"status={status}, time={processing_time_ms}ms, "
        f"severity={'✓' if severity_result else '✗'}, "
        f"fraud={'✓' if fraud_result else '✗'}"
    )

    return ScoringResult(
        schema_version="1.0",
        claim_id=claim_id,
        status=status,
        severity=severity_result,
        fraud=fraud_result,
        duplicate_image_detected=duplicate_image_detected,
        warnings=warnings_list,
        processing_time_ms=processing_time_ms,
    )
