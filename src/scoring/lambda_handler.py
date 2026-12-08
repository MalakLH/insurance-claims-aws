"""
AWS Lambda handler for fraud and severity scoring.

This module provides the Lambda entrypoint that integrates with AWS Step Functions
for end-to-end claim scoring. It handles both Step Functions direct JSON payloads
and API Gateway events, loading the trained fraud model at module import time
for fast warm invocations.

Handler Flow:
1. Detect event type (Step Functions vs API Gateway)
2. Validate inputs against Pydantic contracts
3. Call service.score_claim() for unified scoring
4. Return serialized ScoringResult JSON

Model Caching Strategy:
The fraud model is loaded once at module import time (outside the handler function),
allowing it to persist across warm Lambda invocations. This reduces warm-invoke
latency from ~2s (reload model) to ~200ms (cached model).
"""

import json
import logging
import os
from typing import Any

from src.contracts.document import NormalizedClaimFields
from src.contracts.enums import ProcessingStatus
from src.contracts.vision import VisionResult
from src.scoring import fraud, service

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Model cache - will be loaded on first invocation
_model_loaded = False


def _ensure_model_loaded():
    """Ensure fraud model is loaded (lazy loading on first invocation)."""
    global _model_loaded
    if not _model_loaded:
        artifacts_dir = os.environ.get("ARTIFACTS_DIR", "/var/task/artifacts/fraud_xgb_v1")
        logger.info(f"Loading fraud model from {artifacts_dir}")
        try:
            _ = fraud.load_fraud_model(artifacts_dir=artifacts_dir)
            _model_loaded = True
            logger.info("Fraud model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load fraud model: {e}")
            raise


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """
    AWS Lambda handler for fraud and severity scoring.

    Accepts two event formats:
    1. Step Functions direct JSON: {"claim": {...}, "vision_result": {...}}
    2. API Gateway: {"body": "{\"claim\": {...}, \"vision_result\": {...}}"}

    Args:
        event: Lambda event dict containing claim and vision_result data
        context: Lambda context object (unused)

    Returns:
        Dict with statusCode and body:
        - 200: Successful scoring, body contains ScoringResult JSON
        - 400: Invalid input (missing keys, schema validation failure)
        - 500: Internal error during scoring

    Examples:
        Step Functions payload:
        {
          "claim": {
            "external_claim_number": "CLM-12345",
            "accident_date": "2024-01-15",
            "claimed_amount": 5000.0
          },
          "vision_result": {
            "claim_id": "CLM-12345",
            "status": "success",
            "images": [...]
          }
        }

        Response:
        {
          "statusCode": 200,
          "body": "{\"status\": \"success\", \"severity\": {...}, \"fraud\": {...}}"
        }
    """
    logger.info("Lambda invocation started")
    
    # Ensure model is loaded (lazy loading to avoid init timeout)
    _ensure_model_loaded()

    try:
        # Detect event type and extract payload
        if "claim" in event and "vision_result" in event:
            # Step Functions direct JSON
            payload = event
            logger.info("Detected Step Functions direct JSON payload")
        elif "body" in event:
            # API Gateway event
            try:
                payload = json.loads(event["body"])
                logger.info("Detected API Gateway event, parsed body")
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse API Gateway body: {e}")
                return {
                    "statusCode": 400,
                    "body": json.dumps({"error": f"Invalid JSON in body: {str(e)}"}),
                }
        else:
            logger.error("Invalid event structure: missing 'claim' or 'body' key")
            return {
                "statusCode": 400,
                "body": json.dumps(
                    {
                        "error": "Invalid event structure. Expected Step Functions payload "
                        "with 'claim' and 'vision_result' keys, or API Gateway event with 'body'."
                    }
                ),
            }

        # Validate required keys
        if "claim" not in payload:
            logger.error("Missing 'claim' key in payload")
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Missing required key: 'claim'"}),
            }

        if "vision_result" not in payload:
            logger.error("Missing 'vision_result' key in payload")
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Missing required key: 'vision_result'"}),
            }

        # Validate and parse inputs using Pydantic contracts
        try:
            normalized_fields = NormalizedClaimFields.model_validate(payload["claim"])
            logger.debug(f"Validated NormalizedClaimFields: {normalized_fields}")
        except Exception as e:
            logger.error(f"NormalizedClaimFields validation failed: {e}")
            return {
                "statusCode": 400,
                "body": json.dumps(
                    {"error": f"Invalid claim data: {str(e)}", "field": "claim"}
                ),
            }

        try:
            vision_result = VisionResult.model_validate(payload["vision_result"])
            logger.debug(f"Validated VisionResult for claim_id={vision_result.claim_id}")
        except Exception as e:
            logger.error(f"VisionResult validation failed: {e}")
            return {
                "statusCode": 400,
                "body": json.dumps(
                    {
                        "error": f"Invalid vision_result data: {str(e)}",
                        "field": "vision_result",
                    }
                ),
            }

        # Execute unified scoring
        claim_id = vision_result.claim_id
        logger.info(f"Starting scoring for claim_id={claim_id}")

        try:
            scoring_result = service.score_claim(
                normalized_fields=normalized_fields,
                vision_result=vision_result,
                claim_id=claim_id,
            )
            logger.info(
                f"Scoring complete: status={scoring_result.status}, "
                f"processing_time={scoring_result.processing_time_ms}ms"
            )
        except Exception as e:
            logger.exception(f"Scoring failed for claim_id={claim_id}: {e}")
            return {
                "statusCode": 500,
                "body": json.dumps(
                    {
                        "error": f"Scoring execution failed: {str(e)}",
                        "claim_id": claim_id,
                    }
                ),
            }

        # Serialize result to JSON
        result_dict = scoring_result.model_dump(mode="json")

        return {
            "statusCode": 200,
            "body": json.dumps(result_dict),
        }

    except Exception as e:
        # Catch-all for unexpected errors
        logger.exception(f"Unexpected error in Lambda handler: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": f"Internal server error: {str(e)}"}),
        }
