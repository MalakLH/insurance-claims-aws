
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.decision import ClaimDecision
from src.contracts.enums import (
    ClaimStatus,
    DecisionReason,
    RoutingDecision,
)
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.storage import S3Storage
from src.finalization.handler import (
    lambda_handler as local_lambda_handler,
)
from src.ingestion.repository import ClaimRepository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

ARTIFACT_DIRECTORY = Path(
    "data/generated/scoring_orchestration_smoke"
)

FINALIZATION_TEST_MODE = os.getenv(
    "FINALIZATION_TEST_MODE",
    "local",
)

FINALIZATION_FUNCTION = os.getenv(
    "FINALIZATION_FUNCTION",
    "insurance-claims-finalization",
)

OUTPUT_DIRECTORY = Path(
    "data/generated/finalization_smoke"
)

if FINALIZATION_TEST_MODE == "deployed":
    OUTPUT_DIRECTORY = (
        OUTPUT_DIRECTORY / "deployed"
    )


def lambda_handler(event, context):
    """Execute the same tests locally or against AWS Lambda."""

    if FINALIZATION_TEST_MODE == "local":
        return local_lambda_handler(
            event,
            context,
        )

    if FINALIZATION_TEST_MODE != "deployed":
        raise ValueError(
            f"Unsupported test mode: "
            f"{FINALIZATION_TEST_MODE}"
        )

    response = get_aws_client("lambda").invoke(
        FunctionName=FINALIZATION_FUNCTION,
        InvocationType="RequestResponse",
        Payload=json.dumps(event).encode("utf-8"),
    )

    with response["Payload"] as stream:
        raw_payload = stream.read()

    assert response["StatusCode"] == 200

    if response.get("FunctionError"):
        pytest.fail(
            raw_payload.decode(errors="replace")
        )

    output = json.loads(raw_payload)

    assert isinstance(output, dict)

    return output

@pytest.fixture
def repository():
    return ClaimRepository()


@pytest.fixture
def storage():
    return S3Storage()


@pytest.fixture
def register_processing_claim(repository):
    """Create isolated lifecycle fixtures in real DynamoDB."""

    registered = []

    def register(claim_id):
        execution_arn = (
            f"integration-test-finalization-{uuid4().hex}"
        )

        repository.table.put_item(
            Item={
                "claim_id": claim_id,
                "claimant_id": "integration-test",
                "status": ClaimStatus.PROCESSING.value,
                "schema_version": "1.0",
                "execution_arn": execution_arn,
            },
            ConditionExpression=(
                "attribute_not_exists(claim_id)"
            ),
        )

        registered.append(
            (claim_id, execution_arn)
        )

        return execution_arn

    yield register

    # Remove only records created by this test.
    # Keep versioned S3 evidence for subsequent tests.
    for claim_id, execution_arn in registered:
        repository.table.delete_item(
            Key={"claim_id": claim_id},
            ConditionExpression=(
                "execution_arn = :execution"
            ),
            ExpressionAttributeValues={
                ":execution": execution_arn,
            },
        )


def load_artifact(scenario):
    path = (
        ARTIFACT_DIRECTORY
        / f"lambda_{scenario}.json"
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def build_event(
    artifact,
    execution_arn,
):
    scoring_event = artifact["event"]

    return {
        "action": "finalize",
        "claim_id": scoring_event["claim_id"],
        "execution_arn": execution_arn,
        "document_reference": scoring_event[
            "document_reference"
        ],
        "vision_reference": scoring_event[
            "vision_reference"
        ],
        "scoring_reference": artifact[
            "adapter_output"
        ]["result_reference"],
    }


def verify_persisted_results(
    repository,
    storage,
    event,
    output,
):
    claim_id = event["claim_id"]

    record = repository.get_claim(claim_id)

    assert record is not None
    assert record["status"] == output["status"]

    assert record["execution_arn"] == (
        event["execution_arn"]
    )

    assert record["decision"] == output["decision"]

    assert record["decision_reasons"] == (
        output["reasons"]
    )

    assert record["decision_reference"] == (
        output["decision_reference"]
    )

    assert record["summary_reference"] == (
        output["summary_reference"]
    )

    reference_fields = {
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

    for event_field, record_field in (
        reference_fields.items()
    ):
        expected = event.get(event_field)

        if expected is None:
            assert record_field not in record

        else:
            assert record[record_field] == expected

    decision_reference = (
        S3ObjectReference.model_validate(
            output["decision_reference"]
        )
    )

    summary_reference = (
        S3ObjectReference.model_validate(
            output["summary_reference"]
        )
    )

    for reference in (
        decision_reference,
        summary_reference,
    ):
        assert reference.version_id
        assert reference.version_id != "null"
        assert storage.object_exists(reference)

        assert reference.key.startswith(
            f"claims/{claim_id}/results/finalization/"
        )

    decision = ClaimDecision.model_validate(
        storage.download_json(decision_reference)
    )

    summary = storage.download_json(
        summary_reference
    )

    assert decision.claim_id == claim_id
    assert decision.schema_version == "1.0"

    assert decision.decision.value == (
        output["decision"]
    )

    assert [
        reason.value for reason in decision.reasons
    ] == output["reasons"]

    assert record["policy_version"] == (
        decision.policy_version
    )

    assert record["processing_completed_at"] == (
        decision.decided_at.isoformat()
    )

    assert summary["claim_id"] == claim_id
    assert summary["schema_version"] == "1.0"
    assert summary["method"] == "deterministic"

    assert summary["decision"] == (
        decision.decision.value
    )

    assert summary["policy_version"] == (
        decision.policy_version
    )

    assert summary["generated_at"] == (
        decision.decided_at.isoformat()
    )

    assert "DOCUMENT INFORMATION" in summary["summary"]
    assert "VISUAL DAMAGE ANALYSIS" in summary["summary"]
    assert "RISK ASSESSMENT" in summary["summary"]
    assert "ROUTING DECISION" in summary["summary"]

    return decision, summary


def save_artifact(
    scenario,
    event,
    output,
    decision,
    summary,
    elapsed,
):
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = OUTPUT_DIRECTORY / f"{scenario}.json"

    path.write_text(
        json.dumps(
            {
                "scenario": scenario,
                "event": event,
                "output": output,
                "decision": decision.model_dump(
                    mode="json"
                ),
                "summary": summary,
                "duration_seconds": elapsed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print(f"FINALIZATION PASSED: {scenario}")
    print("=" * 60)

    print(f"Claim ID: {event['claim_id']}")
    print(f"Status: {output['status']}")
    print(f"Decision: {output['decision']}")
    print(f"Reasons: {output['reasons']}")

    print(
        f"Fraud score: "
        f"{decision.fraud_score}"
    )

    print(
        f"Severity score: "
        f"{decision.severity_score}"
    )

    print(
        f"Document confidence: "
        f"{decision.document_confidence}"
    )

    print(
        f"Vision confidence: "
        f"{decision.vision_confidence}"
    )

    print(f"Duration: {elapsed:.2f}s")
    print(f"Local artifact: {path}")


@pytest.mark.parametrize(
    ("scenario", "expected_reason"),
    [
        (
            "unique_images",
            DecisionReason.LOW_VISION_CONFIDENCE,
        ),
        (
            "duplicate_images",
            DecisionReason.DUPLICATE_IMAGE,
        ),
        (
            "unsupported_currency",
            DecisionReason.PROCESSING_FAILURE,
        ),
    ],
)
def test_real_human_review_routing(
    repository,
    storage,
    register_processing_claim,
    scenario,
    expected_reason,
):
    artifact = load_artifact(scenario)

    claim_id = artifact["event"]["claim_id"]

    execution_arn = register_processing_claim(
        claim_id
    )

    event = build_event(
        artifact,
        execution_arn,
    )

    started_at = time.monotonic()

    output = lambda_handler(event, None)

    elapsed = time.monotonic() - started_at

    assert output["status"] == (
        ClaimStatus.PENDING_REVIEW.value
    )

    assert output["decision"] == (
        RoutingDecision.HUMAN_REVIEW.value
    )

    assert expected_reason.value in output["reasons"]

    decision, summary = verify_persisted_results(
        repository,
        storage,
        event,
        output,
    )

    save_artifact(
        scenario,
        event,
        output,
        decision,
        summary,
        elapsed,
    )


def test_real_fast_track_routing(
    repository,
    storage,
    register_processing_claim,
):
    artifact = load_artifact("unique_images")

    claim_id = artifact["event"]["claim_id"]

    execution_arn = register_processing_claim(
        claim_id
    )

    event = build_event(
        artifact,
        execution_arn,
    )

    original_reference = (
        S3ObjectReference.model_validate(
            event["vision_reference"]
        )
    )

    vision = VisionResult.model_validate(
        storage.download_json(original_reference)
    )

    # Controlled routing fixture.
    # This is not a new inference or measured model result.
    vision.overall_confidence = 0.95
    vision.raw_result = None

    for image in vision.images:
        for detection in image.detections:
            detection.confidence = 0.95

    fixture_id = uuid4().hex

    fixture_reference = storage.upload_json(
        vision.model_dump(mode="json"),
        (
            f"claims/{claim_id}/results/vision/"
            f"routing-fixture-{fixture_id}/"
            "vision_result.json"
        ),
    )

    event["vision_reference"] = (
        fixture_reference.model_dump(mode="json")
    )

    started_at = time.monotonic()

    output = lambda_handler(event, None)

    elapsed = time.monotonic() - started_at

    assert output["status"] == (
        ClaimStatus.FAST_TRACKED.value
    )

    assert output["decision"] == (
        RoutingDecision.FAST_TRACK.value
    )

    assert output["reasons"] == [
        DecisionReason.LOW_RISK.value
    ]

    decision, summary = verify_persisted_results(
        repository,
        storage,
        event,
        output,
    )

    assert decision.fraud_score <= 0.30
    assert decision.severity_score <= 0.40
    assert decision.document_confidence >= 0.85
    assert decision.vision_confidence >= 0.70

    save_artifact(
        "controlled_fast_track",
        event,
        output,
        decision,
        summary,
        elapsed,
    )


def test_real_missing_results(
    repository,
    storage,
    register_processing_claim,
):
    claim_id = f"FINAL-IT-{uuid4().hex}"

    execution_arn = register_processing_claim(
        claim_id
    )

    event = {
        "action": "finalize",
        "claim_id": claim_id,
        "execution_arn": execution_arn,
        "document_reference": None,
        "vision_reference": None,
        "scoring_reference": None,
    }

    started_at = time.monotonic()

    output = lambda_handler(event, None)

    elapsed = time.monotonic() - started_at

    assert output["status"] == "pending_review"

    assert (
        DecisionReason.PROCESSING_FAILURE.value
        in output["reasons"]
    )

    assert (
        DecisionReason.MISSING_REQUIRED_FIELDS.value
        in output["reasons"]
    )

    assert (
        DecisionReason.INCOMPLETE_SCORING.value
        in output["reasons"]
    )

    decision, summary = verify_persisted_results(
        repository,
        storage,
        event,
        output,
    )

    save_artifact(
        "missing_results",
        event,
        output,
        decision,
        summary,
        elapsed,
    )


def test_real_finalization_retry(
    repository,
    register_processing_claim,
):
    artifact = load_artifact("unique_images")

    claim_id = artifact["event"]["claim_id"]

    execution_arn = register_processing_claim(
        claim_id
    )

    event = build_event(
        artifact,
        execution_arn,
    )

    first = lambda_handler(event, None)

    original_record = repository.get_claim(
        claim_id
    )

    second = lambda_handler(event, None)

    updated_record = repository.get_claim(
        claim_id
    )

    assert first == second
    assert original_record == updated_record

    assert first["decision_reference"] == (
        second["decision_reference"]
    )

    assert first["summary_reference"] == (
        second["summary_reference"]
    )

    print("\nFinalization retry passed")
    print("Decision version unchanged")
    print("Summary version unchanged")
    print("DynamoDB record unchanged")


def test_real_workflow_failure(
    repository,
    register_processing_claim,
):
    claim_id = f"FINAL-FAIL-{uuid4().hex}"

    execution_arn = register_processing_claim(
        claim_id
    )

    event = {
        "action": "fail",
        "claim_id": claim_id,
        "execution_arn": execution_arn,
        "error_code": "States.TaskFailed",
        "error_message": (
            "Controlled integration test failure"
        ),
    }

    first = lambda_handler(event, None)

    assert first["status"] == "failed"
    assert first["failure_recorded"] is True

    record = repository.get_claim(claim_id)

    assert record["status"] == "failed"

    assert record["error_code"] == (
        event["error_code"]
    )

    assert record["error_message"] == (
        event["error_message"]
    )

    assert "decision_reference" not in record
    assert "summary_reference" not in record

    second = lambda_handler(event, None)

    assert first == second

    assert repository.get_claim(claim_id) == record

    print("\nWorkflow failure persistence passed")
    print("Failure retry is idempotent")
