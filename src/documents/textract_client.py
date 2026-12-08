import time
from typing import Any

from src.contracts.common import S3ObjectReference
from src.core.aws import get_aws_client
from src.documents.queries import build_analysis_options


class TextractJobError(RuntimeError):
    """Raised when a Textract job fails."""


class TextractTimeoutError(TimeoutError):
    """Raised when a Textract job exceeds its waiting deadline."""


class TextractClient:
    """Asynchronous Textract document analysis client."""

    def __init__(self) -> None:
        self.client = get_aws_client("textract")

    def start_analysis(
        self,
        document: S3ObjectReference,
        client_request_token: str | None = None,
    ) -> str:
        """Submit an S3 document for asynchronous analysis."""
        s3_object = {
            "Bucket": document.bucket,
            "Name": document.key,
        }

        if document.version_id:
            s3_object["Version"] = document.version_id

        parameters = {
            "DocumentLocation": {
                "S3Object": s3_object,
            },
            **build_analysis_options(),
        }

        if client_request_token is not None:
            parameters["ClientRequestToken"] = client_request_token

        response = self.client.start_document_analysis(**parameters)

        return response["JobId"]

    def get_job_status(
        self,
        job_id: str,
    ) -> dict[str, Any]:
        """Retrieve the current job status and first result page."""
        return self.client.get_document_analysis(
            JobId=job_id,
            MaxResults=1000,
        )

    def wait_for_completion(
        self,
        job_id: str,
        timeout_seconds: float = 300,
        poll_interval_seconds: float = 3,
    ) -> dict[str, Any]:
        """Wait locally until a job reaches a terminal state."""
        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")

        if poll_interval_seconds <= 0:
            raise ValueError("Polling interval must be positive")

        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            response = self.get_job_status(job_id)

            status = response.get("JobStatus")

            if status in {"SUCCEEDED", "PARTIAL_SUCCESS"}:
                return response

            if status == "FAILED":
                message = response.get(
                    "StatusMessage",
                    "Unknown Textract error",
                )

                raise TextractJobError(f"Textract job {job_id} failed: {message}")

            if status != "IN_PROGRESS":
                raise TextractJobError(f"Unexpected Textract job status: {status}")

            remaining = deadline - time.monotonic()

            if remaining > 0:
                time.sleep(min(poll_interval_seconds, remaining))

        raise TextractTimeoutError(
            f"Textract job {job_id} exceeded {timeout_seconds} seconds"
        )

    def fetch_results(
        self,
        job_id: str,
        first_response: dict[str, Any] | None = None,
        timeout_seconds: float = 120,
    ) -> list[dict[str, Any]]:
        """Retrieve all paginated Textract responses."""
        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")

        deadline = time.monotonic() + timeout_seconds

        response = (
            first_response
            if first_response is not None
            else self.get_job_status(job_id)
        )

        responses = []
        seen_tokens = set()

        while True:
            status = response.get("JobStatus")

            if status not in {"SUCCEEDED", "PARTIAL_SUCCESS"}:
                raise TextractJobError(
                    f"Cannot retrieve results for job {job_id} with status {status}"
                )

            responses.append(response)

            next_token = response.get("NextToken")

            if not next_token:
                return responses

            if next_token in seen_tokens:
                raise TextractJobError("Repeated Textract pagination token")

            seen_tokens.add(next_token)

            if time.monotonic() >= deadline:
                raise TextractTimeoutError(
                    f"Result retrieval timed out for job {job_id}"
                )

            response = self.client.get_document_analysis(
                JobId=job_id,
                MaxResults=1000,
                NextToken=next_token,
            )

    def analyze_document(
        self,
        document: S3ObjectReference,
        timeout_seconds: float = 300,
        poll_interval_seconds: float = 3,
    ) -> list[dict[str, Any]]:
        """Submit, wait for and retrieve document analysis."""
        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")

        if poll_interval_seconds <= 0:
            raise ValueError("Polling interval must be positive")

        job_id = self.start_analysis(document)

        first_response = self.wait_for_completion(
            job_id,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )

        return self.fetch_results(
            job_id,
            first_response=first_response,
        )
