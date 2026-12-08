import json
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from pydantic import TypeAdapter

from src.contracts.claim import ClaimId
from src.contracts.feedback import ReviewFeedback
from src.core.aws import get_aws_session
from src.core.config import get_settings
from src.submission.schemas import (
    CreateUploadsRequest,
    SubmitClaimRequest,
)

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)

REQUEST_TIMEOUT_SECONDS = 35


class ClaimsApiError(RuntimeError):
    """An unsuccessful response from the claims API."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message

        super().__init__(f"HTTP {status_code}: {code} - {message}")


class ClaimsApiClient:
    """IAM-authenticated client for the insurance claims API."""

    def __init__(
        self,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()

        self.base_url = (base_url or settings.api_base_url).rstrip("/")

        if not self.base_url.startswith("https://"):
            raise ValueError("A valid HTTPS API_BASE_URL is required")

        self.region = settings.aws_default_region
        self.session = get_aws_session()

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"

        if query:
            url = f"{url}?{urlencode(query)}"

        body = None

        headers = {
            "Accept": "application/json",
        }

        if payload is not None:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

            headers["Content-Type"] = "application/json"

        credentials = self.session.get_credentials()

        if credentials is None:
            raise RuntimeError("AWS credentials are unavailable")

        aws_request = AWSRequest(
            method=method,
            url=url,
            data=body,
            headers=headers,
        )

        SigV4Auth(
            credentials.get_frozen_credentials(),
            "execute-api",
            self.region,
        ).add_auth(aws_request)

        request = Request(
            url=url,
            data=body,
            headers=dict(aws_request.headers.items()),
            method=method,
        )

        try:
            with urlopen(
                request,
                timeout=REQUEST_TIMEOUT_SECONDS,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as exc:
            try:
                error = json.loads(exc.read().decode("utf-8"))

                if not isinstance(error, dict):
                    error = {}

            except (ValueError, UnicodeDecodeError):
                error = {}

            finally:
                exc.close()

            raise ClaimsApiError(
                status_code=exc.code,
                code=error.get("error", "HTTP_ERROR"),
                message=error.get(
                    "message",
                    "API request failed",
                ),
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Unexpected API response format")

        return result

    def create_uploads(
        self,
        request: CreateUploadsRequest,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/claims/uploads",
            payload=request.model_dump(mode="json"),
        )

    def submit_claim(
        self,
        claim_id: str,
        request: SubmitClaimRequest,
    ) -> dict[str, Any]:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)

        return self._request(
            "POST",
            f"/claims/{claim_id}/submit",
            payload=request.model_dump(mode="json"),
        )

    def list_claims(
        self,
        limit: int = 50,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        query = {"limit": limit}

        if cursor is not None:
            query["cursor"] = CLAIM_ID_ADAPTER.validate_python(cursor)

        return self._request(
            "GET",
            "/claims",
            query=query,
        )

    def get_claim(
        self,
        claim_id: str,
    ) -> dict[str, Any]:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)

        return self._request(
            "GET",
            f"/claims/{claim_id}",
        )

    def get_results(
        self,
        claim_id: str,
    ) -> dict[str, Any]:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)

        return self._request(
            "GET",
            f"/claims/{claim_id}/results",
        )

    def submit_review(
        self,
        feedback: ReviewFeedback,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/claims/{feedback.claim_id}/review",
            payload=feedback.model_dump(mode="json"),
        )

    def get_feedback(
        self,
        claim_id: str,
    ) -> dict[str, Any]:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)

        return self._request(
            "GET",
            f"/claims/{claim_id}/review",
        )
