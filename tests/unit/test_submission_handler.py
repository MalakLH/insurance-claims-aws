import base64
import json
from decimal import Decimal
from unittest.mock import patch

import pytest

from src.ingestion.repository import ClaimStateError
from src.submission.finalization import (
    InvalidUploadError,
    SubmissionConflictError,
)
from src.submission.handler import (
    lambda_handler,
    parse_body,
    response,
)
from src.submission.queries import ClaimNotFoundError

CLAIM_ID = "CLM-TEST-001"


def make_event(
    route,
    body=None,
    claim_id=CLAIM_ID,
    query=None,
):
    return {
        "version": "2.0",
        "routeKey": route,
        "pathParameters": {
            "claim_id": claim_id,
        },
        "queryStringParameters": query,
        "body": (json.dumps(body) if body is not None else None),
        "isBase64Encoded": False,
    }


def decode(result):
    return json.loads(result["body"])


def test_json_response():
    result = response(
        200,
        {
            "amount": Decimal("649.50"),
            "count": Decimal("2"),
        },
    )

    assert result["statusCode"] == 200
    assert decode(result) == {
        "amount": 649.5,
        "count": 2,
    }


def test_base64_body():
    payload = {"test": "value"}

    event = {
        "body": base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"),
        "isBase64Encoded": True,
    }

    assert parse_body(event) == payload


@pytest.mark.parametrize(
    "body",
    [None, "", "{invalid", "[]", '"text"'],
)
def test_invalid_body(body):
    event = make_event("POST /claims/uploads")
    event["body"] = body

    result = lambda_handler(event, None)

    assert result["statusCode"] == 400


def test_unknown_route():
    result = lambda_handler(
        make_event("GET /unknown"),
        None,
    )

    assert result["statusCode"] == 404
    assert decode(result)["error"] == "ROUTE_NOT_FOUND"


def test_invalid_claim_id():
    result = lambda_handler(
        make_event(
            "GET /claims/{claim_id}",
            claim_id="../invalid",
        ),
        None,
    )

    assert result["statusCode"] == 400


@patch("src.submission.handler.ClaimQueryService")
def test_get_claim(service):
    service.return_value.get_claim.return_value = {
        "claim_id": CLAIM_ID,
        "status": "processing",
        "execution_arn": "internal-arn",
        "manifest_bucket": "internal-bucket",
    }

    result = lambda_handler(
        make_event("GET /claims/{claim_id}"),
        None,
    )

    assert result["statusCode"] == 200

    assert decode(result) == {
        "claim_id": CLAIM_ID,
        "status": "processing",
    }


@patch("src.submission.handler.ClaimQueryService")
def test_missing_claim(service):
    service.return_value.get_claim.side_effect = ClaimNotFoundError("Missing claim")

    result = lambda_handler(
        make_event("GET /claims/{claim_id}"),
        None,
    )

    assert result["statusCode"] == 404
    assert decode(result)["error"] == "CLAIM_NOT_FOUND"


@patch("src.submission.handler.ClaimQueryService")
def test_get_results(service):
    service.return_value.get_results.return_value = {
        "claim_id": CLAIM_ID,
        "document": {
            "status": "success",
        },
        "vision": None,
    }

    result = lambda_handler(
        make_event("GET /claims/{claim_id}/results"),
        None,
    )

    assert result["statusCode"] == 200
    assert decode(result)["document"]["status"] == "success"
    assert decode(result)["vision"] is None


@patch("src.submission.handler.ClaimQueryService")
def test_list_claims(service):
    service.return_value.list_claims.return_value = {
        "claims": [
            {
                "claim_id": CLAIM_ID,
                "status": "processing",
            }
        ],
        "count": 1,
        "next_key": {"claim_id": CLAIM_ID},
    }

    result = lambda_handler(
        make_event(
            "GET /claims",
            query={"limit": "10"},
        ),
        None,
    )

    assert result["statusCode"] == 200
    assert decode(result)["count"] == 1
    assert decode(result)["next_cursor"] == CLAIM_ID

    service.return_value.list_claims.assert_called_once_with(
        limit=10,
        exclusive_start_key=None,
    )


@patch("src.submission.handler.UploadService")
def test_create_uploads(service):
    service.return_value.create_uploads.return_value.model_dump.return_value = {
        "claim_id": CLAIM_ID,
    }

    result = lambda_handler(
        make_event(
            "POST /claims/uploads",
            body={
                "claimant_id": "CUSTOMER-001",
                "document": {
                    "content_type": "application/pdf",
                    "size_bytes": 1024,
                },
                "images": [
                    {
                        "content_type": "image/jpeg",
                        "size_bytes": 2048,
                    }
                ],
            },
        ),
        None,
    )

    assert result["statusCode"] == 201
    assert decode(result)["claim_id"] == CLAIM_ID


def submission_event():
    return make_event(
        "POST /claims/{claim_id}/submit",
        body={
            "claimant_id": "CUSTOMER-001",
            "document": {
                "key": f"claims/{CLAIM_ID}/documents/claim.pdf",
                "version_id": "version-1",
            },
            "images": [
                {
                    "key": (f"claims/{CLAIM_ID}/images/damage_01.jpg"),
                    "version_id": "version-2",
                }
            ],
        },
    )


@pytest.mark.parametrize(
    ("already_submitted", "expected_status"),
    [(False, 202), (True, 200)],
)
@patch("src.submission.handler.FinalizationService")
def test_submit_claim(
    service,
    already_submitted,
    expected_status,
):
    submission = service.return_value.submit.return_value
    submission.already_submitted = already_submitted

    submission.model_dump.return_value = {
        "claim_id": CLAIM_ID,
        "status": "accepted",
        "already_submitted": already_submitted,
    }

    result = lambda_handler(
        submission_event(),
        None,
    )

    assert result["statusCode"] == expected_status


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        (InvalidUploadError("Invalid file"), 400),
        (SubmissionConflictError("Conflict"), 409),
        (ClaimStateError("Invalid state"), 409),
    ],
)
@patch("src.submission.handler.FinalizationService")
def test_submission_errors(
    service,
    exception,
    expected_status,
):
    service.return_value.submit.side_effect = exception

    result = lambda_handler(
        submission_event(),
        None,
    )

    assert result["statusCode"] == expected_status


@patch("src.submission.handler.ClaimQueryService")
def test_internal_error_is_hidden(service):
    service.return_value.get_claim.side_effect = RuntimeError(
        "Sensitive internal details"
    )

    result = lambda_handler(
        make_event("GET /claims/{claim_id}"),
        None,
    )

    assert result["statusCode"] == 500
    assert "Sensitive internal details" not in result["body"]
