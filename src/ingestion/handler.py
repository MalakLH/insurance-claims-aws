import logging
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from src.ingestion.events import InvalidIngestionEvent
from src.ingestion.manifest import InvalidManifestError
from src.ingestion.repository import ClaimConflictError
from src.ingestion.service import IngestionService

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    """Reuse the service across warm Lambda invocations."""
    return IngestionService()


def lambda_handler(
    event: dict[str, Any],
    context: Any,
) -> dict[str, Any]:
    """Handle S3 manifest upload events from EventBridge."""

    request_id = getattr(
        context,
        "aws_request_id",
        "local",
    )

    logger.info(
        "Received ingestion event. request_id=%s",
        request_id,
    )

    try:
        service = get_ingestion_service()
        result = service.process_event(event)

    except (
        InvalidIngestionEvent,
        InvalidManifestError,
        ClaimConflictError,
    ) as exc:
        logger.warning(
            "Submission rejected. request_id=%s reason=%s",
            request_id,
            type(exc).__name__,
        )

        return {
            "status": "rejected",
            "reason": type(exc).__name__,
            "message": str(exc),
        }

    logger.info(
        "Claim ingestion completed. claim_id=%s status=%s execution_reused=%s",
        result.claim_id,
        result.status,
        result.execution_reused,
    )

    return asdict(result)
