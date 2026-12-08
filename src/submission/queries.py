import json
from typing import Any

from pydantic import TypeAdapter

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.core.aws import get_aws_client
from src.core.storage import S3Storage
from src.ingestion.repository import ClaimRepository

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)

RESULT_REFERENCES = {
    "document": "document_result_reference",
    "vision": "vision_result_reference",
    "scoring": "scoring_result_reference",
    "decision": "decision_reference",
    "feedback": "feedback_reference",
    "summary": "summary_reference",
}

class ClaimNotFoundError(LookupError):
    """The requested claim does not exist."""


class ClaimQueryService:
    """Read claim state and persisted processing results."""

    def __init__(
        self,
        repository: ClaimRepository | None = None,
        storage: S3Storage | None = None,
    ) -> None:
        self.repository = repository if repository is not None else ClaimRepository()

        self.storage = storage if storage is not None else S3Storage()

    def get_claim(self, claim_id: str) -> dict[str, Any]:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)

        record = self.repository.get_claim(claim_id)

        if record is None:
            raise ClaimNotFoundError(f"Claim {claim_id} does not exist")

        return record

    def _load_result(
        self,
        claim_id: str,
        reference_data: dict[str, Any],
    ) -> dict[str, Any]:
        reference = S3ObjectReference.model_validate(reference_data)

        if reference.bucket != self.storage.bucket:
            raise ValueError("Unexpected result bucket")

        if not reference.key.startswith(f"claims/{claim_id}/"):
            raise ValueError("Unexpected result key")

        if not reference.version_id or reference.version_id == "null":
            raise ValueError("Result reference must be versioned")

        result = self.storage.download_json(reference)

        if not isinstance(result, dict):
            raise ValueError("Invalid persisted result")

        if result.get("claim_id") != claim_id:
            raise ValueError("Result claim ID mismatch")

        return result

    def get_results(self, claim_id: str) -> dict[str, Any]:
        record = self.get_claim(claim_id)

        results = {
    "claim_id": claim_id,
    "status": record["status"],
    "document": None,
    "vision": None,
    "scoring": None,
    "decision": None,
    "feedback": None,
    "summary": None,
    "workflow_status": None,
}
        for name, reference_field in RESULT_REFERENCES.items():
            reference_data = record.get(reference_field)

            if reference_data is not None:
                results[name] = self._load_result(
                    claim_id,
                    reference_data,
                )

        execution_arn = record.get("execution_arn")

        if execution_arn:
            stepfunctions = get_aws_client("stepfunctions")

            execution = stepfunctions.describe_execution(
                executionArn=execution_arn,
            )

            results["workflow_status"] = execution["status"]

            # Compatibility with the current document-only workflow.
            if (
                results["document"] is None
                and execution["status"] == "SUCCEEDED"
                and execution.get("output")
            ):
                output = json.loads(execution["output"])

                if output.get("claim_id") != claim_id:
                    raise ValueError("Workflow claim ID mismatch")

                reference = output.get("result_reference")

                if reference is not None:
                    results["document"] = self._load_result(
                        claim_id,
                        reference,
                    )

        return results

    def list_claims(
        self,
        limit: int = 50,
        exclusive_start_key: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100")

        parameters: dict[str, Any] = {
            "Limit": limit,
        }

        if exclusive_start_key is not None:
            parameters["ExclusiveStartKey"] = exclusive_start_key

        response = self.repository.table.scan(**parameters)

        return {
            "claims": response.get("Items", []),
            "count": response.get("Count", 0),
            "next_key": response.get("LastEvaluatedKey"),
        }
