import base64
import binascii
import json
import logging
from decimal import Decimal
from typing import Any

from pydantic import TypeAdapter, ValidationError

from src.contracts.claim import ClaimId
from src.contracts.feedback import ReviewFeedback
from src.ingestion.repository import ClaimStateError
from src.submission.finalization import (
    FinalizationService,
    InvalidUploadError,
    SubmissionConflictError,
)
from src.submission.queries import (
    ClaimNotFoundError,
    ClaimQueryService,
)
from src.submission.reviews import ReviewOperations
from src.submission.schemas import (
    CreateUploadsRequest,
    SubmitClaimRequest,
)
from src.submission.uploads import UploadService

logger = logging.getLogger(__name__)

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)

PUBLIC_CLAIM_FIELDS = (
    "claim_id",
    "claimant_id",
    "status",
    "submitted_at",
    "created_at",
    "updated_at",
    "decision",
    "decision_reasons",
    "policy_version",
    "processing_completed_at",
    "review_outcome",
    "reviewed_at",
    "error_code",
)


def serialize_json(value: Any) -> Any:
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)

        return float(value)

    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def response(
    status_code: int,
    payload: Any,
) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Cache-Control": "no-store",
        },
        "body": json.dumps(
            payload,
            default=serialize_json,
            ensure_ascii=False,
            allow_nan=False,
        ),
        "isBase64Encoded": False,
    }


def error_response(
    status_code: int,
    code: str,
    message: str,
) -> dict[str, Any]:
    return response(
        status_code,
        {
            "error": code,
            "message": message,
        },
    )


def parse_body(event: dict[str, Any]) -> dict[str, Any]:
    body = event.get("body")

    if not isinstance(body, str) or not body.strip():
        raise ValueError("Request body is required")

    if event.get("isBase64Encoded"):
        try:
            body = base64.b64decode(
                body,
                validate=True,
            ).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise ValueError("Invalid encoded body") from exc

    payload = json.loads(body)

    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    return payload


def get_claim_id(event: dict[str, Any]) -> str:
    parameters = event.get("pathParameters") or {}

    return CLAIM_ID_ADAPTER.validate_python(parameters.get("claim_id"))


def public_claim(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record[key] for key in PUBLIC_CLAIM_FIELDS if key in record}


def dispatch(event: dict[str, Any]) -> dict[str, Any]:
    route = event.get("routeKey")

    if route == "POST /claims/uploads":
        request = CreateUploadsRequest.model_validate(parse_body(event))

        result = UploadService().create_uploads(request)

        return response(
            201,
            result.model_dump(mode="json"),
        )

    if route == "POST /claims/{claim_id}/submit":
        claim_id = get_claim_id(event)

        request = SubmitClaimRequest.model_validate(parse_body(event))

        result = FinalizationService().submit(
            claim_id,
            request,
        )

        return response(
            200 if result.already_submitted else 202,
            result.model_dump(mode="json"),
        )

    if route == "GET /claims":
        parameters = event.get("queryStringParameters") or {}

        limit = int(parameters.get("limit", "50"))
        cursor = parameters.get("cursor")

        start_key = None

        if cursor is not None:
            cursor = CLAIM_ID_ADAPTER.validate_python(cursor)
            start_key = {"claim_id": cursor}

        result = ClaimQueryService().list_claims(
            limit=limit,
            exclusive_start_key=start_key,
        )

        next_key = result.get("next_key")

        return response(
            200,
            {
                "claims": [public_claim(claim) for claim in result["claims"]],
                "count": result["count"],
                "next_cursor": (next_key["claim_id"] if next_key else None),
            },
        )

    if route == "GET /claims/{claim_id}":
        claim_id = get_claim_id(event)

        record = ClaimQueryService().get_claim(claim_id)

        return response(200, public_claim(record))

    if route == "GET /claims/{claim_id}/results":
        claim_id = get_claim_id(event)

        result = ClaimQueryService().get_results(claim_id)

        return response(200, result)

    if route == "POST /claims/{claim_id}/review":
        claim_id = get_claim_id(event)

        feedback = ReviewFeedback.model_validate(parse_body(event))

        ClaimQueryService().get_claim(claim_id)

        result = ReviewOperations().submit_review(
            claim_id,
            feedback,
        )

        return response(200, public_claim(result))

    if route == "GET /claims/{claim_id}/review":
        claim_id = get_claim_id(event)

        ClaimQueryService().get_claim(claim_id)

        feedback = ReviewOperations().get_feedback(claim_id)

        if feedback is None:
            return error_response(
                404,
                "FEEDBACK_NOT_FOUND",
                "No review feedback is available",
            )

        return response(200, feedback)

    return error_response(
        404,
        "ROUTE_NOT_FOUND",
        "Requested endpoint does not exist",
    )


def lambda_handler(
    event: dict[str, Any],
    context: Any,
) -> dict[str, Any]:
    try:
        return dispatch(event)

    except ValidationError:
        return error_response(
            400,
            "VALIDATION_ERROR",
            "Request data does not satisfy the schema",
        )

    except InvalidUploadError as exc:
        return error_response(
            400,
            "INVALID_UPLOAD",
            str(exc),
        )

    except ClaimNotFoundError:
        return error_response(
            404,
            "CLAIM_NOT_FOUND",
            "Requested claim does not exist",
        )

    except (SubmissionConflictError, ClaimStateError):
        return error_response(
            409,
            "CLAIM_CONFLICT",
            "Operation conflicts with the current claim state",
        )

    except ValueError:
        return error_response(
            400,
            "INVALID_REQUEST",
            "Request contains invalid data",
        )

    except Exception as exc:
        logger.error(
            "Submission API failure: type=%s request_id=%s",
            type(exc).__name__,
            getattr(context, "aws_request_id", "unknown"),
        )

        return error_response(
            500,
            "INTERNAL_ERROR",
            "An unexpected server error occurred",
        )
