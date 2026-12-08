
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.enums import (
    ClaimStatus,
    DecisionReason,
    RoutingDecision,
)
from src.finalization import handler
from src.ingestion.repository import ClaimStateError

CLAIM_ID = "FINAL-TEST-001"
BUCKET = "test-claims-bucket"
EXECUTION_ARN = "test-execution-001"


def make_reference(
    filename: str,
) -> S3ObjectReference:
    return S3ObjectReference(
        bucket=BUCKET,
        key=f"claims/{CLAIM_ID}/results/{filename}",
        version_id="test-version",
    )


@pytest.fixture
def dependencies(monkeypatch):
    repository = MagicMock()
    storage = MagicMock()

    repository.get_claim.return_value = {
        "claim_id": CLAIM_ID,
        "status": ClaimStatus.PROCESSING.value,
        "execution_arn": EXECUTION_ARN,
    }

    def upload_json(payload, key):
        return S3ObjectReference(
            bucket=BUCKET,
            key=key,
            version_id="test-version",
        )

    storage.upload_json.side_effect = upload_json

    def complete_processing(**kwargs):
        decision = kwargs["decision"]

        record = {
            "claim_id": CLAIM_ID,
            "execution_arn": EXECUTION_ARN,
            "status": (
                ClaimStatus.FAST_TRACKED.value
                if decision.decision
                == RoutingDecision.FAST_TRACK
                else ClaimStatus.PENDING_REVIEW.value
            ),
            "decision": decision.decision.value,
            "decision_reasons": [
                reason.value
                for reason in decision.reasons
            ],
        }

        fields = {
            "decision_reference": "decision_reference",
            "summary_reference": "summary_reference",
            "document_reference": (
                "document_result_reference"
            ),
            "vision_reference": (
                "vision_result_reference"
            ),
            "scoring_reference": (
                "scoring_result_reference"
            ),
        }

        for argument, field in fields.items():
            reference = kwargs.get(argument)

            if reference is not None:
                record[field] = reference.model_dump(
                    mode="json",
                    exclude_none=True,
                )

        repository.get_claim.return_value = record

        return record

    repository.complete_processing.side_effect = (
        complete_processing
    )

    monkeypatch.setattr(
        handler,
        "ClaimRepository",
        lambda: repository,
    )

    monkeypatch.setattr(
        handler,
        "S3Storage",
        lambda: storage,
    )

    monkeypatch.setattr(
        handler,
        "get_settings",
        lambda: SimpleNamespace(
            claims_bucket=BUCKET,
        ),
    )

    return repository, storage


@pytest.fixture
def event():
    return {
        "action": "finalize",
        "claim_id": CLAIM_ID,
        "execution_arn": EXECUTION_ARN,
        "document_reference": None,
        "vision_reference": None,
        "scoring_reference": None,
    }


def test_missing_results_require_review(
    dependencies,
    event,
):
    repository, storage = dependencies

    output = handler.lambda_handler(event, None)

    assert output["claim_id"] == CLAIM_ID
    assert output["status"] == "pending_review"
    assert output["decision"] == "human_review"

    assert (
        DecisionReason.PROCESSING_FAILURE.value
        in output["reasons"]
    )

    assert (
        DecisionReason.INCOMPLETE_SCORING.value
        in output["reasons"]
    )

    assert storage.upload_json.call_count == 2

    repository.complete_processing.assert_called_once()

    decision = (
        repository.complete_processing.call_args
        .kwargs["decision"]
    )

    assert decision.claim_id == CLAIM_ID

    summary_payload = (
        storage.upload_json.call_args_list[1].args[0]
    )

    assert summary_payload["claim_id"] == CLAIM_ID
    assert summary_payload["method"] == "deterministic"
    assert summary_payload["decision"] == "human_review"
    assert "ROUTING DECISION" in summary_payload["summary"]


def test_finalization_retry_reuses_committed_results(
    dependencies,
    event,
):
    repository, storage = dependencies

    first = handler.lambda_handler(event, None)
    second = handler.lambda_handler(event, None)

    assert first == second

    assert storage.upload_json.call_count == 2
    repository.complete_processing.assert_called_once()


def test_retry_after_human_review(
    dependencies,
    event,
):
    repository, storage = dependencies

    first = handler.lambda_handler(event, None)

    repository.get_claim.return_value["status"] = (
        ClaimStatus.REVIEWED.value
    )

    second = handler.lambda_handler(event, None)

    assert second["status"] == "reviewed"

    assert (
        second["decision_reference"]
        == first["decision_reference"]
    )

    assert (
        second["summary_reference"]
        == first["summary_reference"]
    )

    assert storage.upload_json.call_count == 2


def test_conflicting_retry_rejected(
    dependencies,
    event,
):
    repository, storage = dependencies

    handler.lambda_handler(event, None)

    event["document_reference"] = make_reference(
        "document_result.json"
    ).model_dump(mode="json")

    with pytest.raises(
        ClaimStateError,
        match="Conflicting result",
    ):
        handler.lambda_handler(event, None)

    assert storage.upload_json.call_count == 2
    repository.complete_processing.assert_called_once()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bucket", "unexpected-bucket"),
        ("key", "claims/OTHER/results/document.json"),
        ("version_id", None),
        ("version_id", ""),
        ("version_id", "null"),
    ],
)
def test_invalid_result_reference(
    dependencies,
    event,
    field,
    value,
):
    repository, storage = dependencies

    reference = make_reference(
        "document_result.json"
    ).model_dump(mode="json")

    reference[field] = value

    event["document_reference"] = reference

    with pytest.raises(ValueError):
        handler.lambda_handler(event, None)

    storage.download_json.assert_not_called()
    storage.upload_json.assert_not_called()
    repository.complete_processing.assert_not_called()


def test_mismatched_result_claim_id(
    dependencies,
    event,
):
    repository, storage = dependencies

    event["document_reference"] = make_reference(
        "document_result.json"
    ).model_dump(mode="json")

    storage.download_json.return_value = {
        "schema_version": "1.0",
        "claim_id": "OTHER-CLAIM",
    }

    with pytest.raises(
        ValueError,
        match="claim ID mismatch",
    ):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()
    repository.complete_processing.assert_not_called()


def test_conflicting_execution(
    dependencies,
    event,
):
    repository, storage = dependencies

    event["execution_arn"] = "different-execution"

    with pytest.raises(
        ClaimStateError,
        match="Execution conflict",
    ):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()
    repository.complete_processing.assert_not_called()


def test_unregistered_claim(
    dependencies,
    event,
):
    repository, storage = dependencies

    repository.get_claim.return_value = None

    with pytest.raises(
        ClaimStateError,
        match="not registered",
    ):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()


def test_submitted_claim_cannot_be_finalized(
    dependencies,
    event,
):
    repository, storage = dependencies

    repository.get_claim.return_value["status"] = (
        ClaimStatus.SUBMITTED.value
    )

    with pytest.raises(
        ClaimStateError,
        match="Cannot finalize",
    ):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()


def test_concurrent_finalization_recovers(
    dependencies,
    event,
):
    repository, storage = dependencies

    committed = handler.lambda_handler(event, None)

    completed_record = (
        repository.get_claim.return_value.copy()
    )

    repository.get_claim.side_effect = [
        {
            "claim_id": CLAIM_ID,
            "execution_arn": EXECUTION_ARN,
            "status": "processing",
        },
        completed_record,
    ]

    repository.complete_processing.side_effect = (
        ClaimStateError("Concurrent update")
    )

    recovered = handler.lambda_handler(event, None)

    assert recovered == committed

    assert storage.upload_json.call_count == 4


def test_record_workflow_failure(dependencies):
    repository, storage = dependencies

    repository.mark_failed.return_value = {
        "claim_id": CLAIM_ID,
        "status": "failed",
        "error_code": "States.TaskFailed",
    }

    output = handler.lambda_handler(
        {
            "action": "fail",
            "claim_id": CLAIM_ID,
            "execution_arn": EXECUTION_ARN,
            "error_code": "States.TaskFailed",
            "error_message": "Processing task failed",
        },
        None,
    )

    assert output["status"] == "failed"
    assert output["failure_recorded"] is True

    repository.mark_failed.assert_called_once_with(
        claim_id=CLAIM_ID,
        execution_arn=EXECUTION_ARN,
        error_code="States.TaskFailed",
        error_message="Processing task failed",
    )

    storage.upload_json.assert_not_called()


def test_late_failure_does_not_overwrite_decision(
    dependencies,
    event,
):
    repository, storage = dependencies

    handler.lambda_handler(event, None)

    output = handler.lambda_handler(
        {
            "action": "fail",
            "claim_id": CLAIM_ID,
            "execution_arn": EXECUTION_ARN,
            "error_code": "States.Timeout",
            "error_message": "Delayed failure",
        },
        None,
    )

    assert output["status"] == "pending_review"
    assert output["failure_recorded"] is False

    repository.mark_failed.assert_not_called()


def test_unknown_action():
    with pytest.raises(
        ValueError,
        match="Unsupported finalization action",
    ):
        handler.lambda_handler(
            {"action": "unknown"},
            None,
        )

def make_start_event():
    return {
        "action": "start_processing",
        "claim_id": CLAIM_ID,
        "execution_arn": EXECUTION_ARN,
        "manifest_reference": {
            "bucket": BUCKET,
            "key": f"claims/{CLAIM_ID}/manifest.json",
            "version_id": "manifest-version",
        },
    }


def make_manifest_payload():
    return {
        "schema_version": "1.0",
        "claim_id": CLAIM_ID,
        "claimant_id": "test-claimant",
        "submitted_at": "2026-12-08T12:00:00Z",
        "document": {
            "bucket": BUCKET,
            "key": f"claims/{CLAIM_ID}/documents/claim.pdf",
            "version_id": "document-version",
        },
        "images": [
            {
                "bucket": BUCKET,
                "key": f"claims/{CLAIM_ID}/images/damage.jpg",
                "version_id": "image-version",
            }
        ],
    }


def test_start_processing(dependencies):
    repository, storage = dependencies

    event = make_start_event()
    manifest = make_manifest_payload()

    storage.download_json.return_value = manifest

    repository.mark_processing.return_value = {
        "claim_id": CLAIM_ID,
        "status": "processing",
        "execution_arn": EXECUTION_ARN,
    }

    output = handler.lambda_handler(event, None)

    assert output["status"] == "processing"
    assert output["claim_id"] == CLAIM_ID
    assert output["document"] == manifest["document"]
    assert output["images"] == manifest["images"]

    repository.mark_processing.assert_called_once_with(
        claim_id=CLAIM_ID,
        manifest_reference=S3ObjectReference.model_validate(
            event["manifest_reference"]
        ),
        execution_arn=EXECUTION_ARN,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bucket", "wrong-bucket"),
        ("key", "claims/OTHER/manifest.json"),
        ("version_id", None),
        ("version_id", "null"),
    ],
)
def test_start_processing_rejects_invalid_manifest(
    dependencies,
    field,
    value,
):
    repository, storage = dependencies

    event = make_start_event()
    event["manifest_reference"][field] = value

    with pytest.raises(ValueError):
        handler.lambda_handler(event, None)

    storage.download_json.assert_not_called()
    repository.mark_processing.assert_not_called()


def test_start_processing_rejects_wrong_claim(
    dependencies,
):
    repository, storage = dependencies

    manifest = make_manifest_payload()
    manifest["claim_id"] = "OTHER-CLAIM"

    storage.download_json.return_value = manifest

    with pytest.raises(ValueError, match="claim ID mismatch"):
        handler.lambda_handler(make_start_event(), None)

    repository.mark_processing.assert_not_called()


def test_start_processing_rejects_terminal_claim(
    dependencies,
):
    repository, storage = dependencies

    storage.download_json.return_value = make_manifest_payload()

    repository.mark_processing.return_value = {
        "claim_id": CLAIM_ID,
        "status": "fast_tracked",
        "execution_arn": EXECUTION_ARN,
    }

    with pytest.raises(
        ClaimStateError,
        match="Cannot start processing",
    ):
        handler.lambda_handler(make_start_event(), None)
