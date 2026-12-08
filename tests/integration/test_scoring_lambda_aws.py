
import json
import os
import time
from pathlib import Path

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.scoring import ScoringResult
from src.core.aws import get_aws_client
from src.core.storage import S3Storage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

FUNCTION_NAME = os.getenv(
    "SCORING_ORCHESTRATOR_FUNCTION",
    "insurance-claims-scoring-orchestrator",
)

ARTIFACT_DIRECTORY = Path(
    "data/generated/scoring_orchestration_smoke"
)


@pytest.mark.parametrize(
    "scenario",
    [
        "unique_images",
        "duplicate_images",
        "unsupported_currency",
    ],
)
def test_deployed_scoring_orchestrator(scenario):
    artifact_path = (
        ARTIFACT_DIRECTORY / f"{scenario}.json"
    )

    artifact = json.loads(
        artifact_path.read_text(encoding="utf-8")
    )

    event = artifact["event"]

    baseline = ScoringResult.model_validate(
        artifact["scoring_result"]
    )

    storage = S3Storage()

    print(f"\nScenario: {scenario}")
    print(f"Claim ID: {event['claim_id']}")
    print(f"Function: {FUNCTION_NAME}")

    started_at = time.monotonic()

    response = get_aws_client("lambda").invoke(
        FunctionName=FUNCTION_NAME,
        InvocationType="RequestResponse",
        Payload=json.dumps(event).encode("utf-8"),
    )

    with response["Payload"] as stream:
        raw_payload = stream.read()

    invocation_elapsed = time.monotonic() - started_at

    assert response["StatusCode"] == 200

    if response.get("FunctionError"):
        pytest.fail(
            raw_payload.decode(errors="replace")
        )

    output = json.loads(raw_payload)

    assert output["claim_id"] == baseline.claim_id
    assert output["status"] == baseline.status.value

    assert output["duplicate_image_detected"] is (
        baseline.duplicate_image_detected
    )

    result_reference = S3ObjectReference.model_validate(
        output["result_reference"]
    )

    assert result_reference.version_id
    assert result_reference.version_id != "null"
    assert storage.object_exists(result_reference)

    expected_key = (
        f"claims/{baseline.claim_id}/results/scoring/"
        f"{output['scoring_id']}/scoring_result.json"
    )

    assert result_reference.key == expected_key

    result = ScoringResult.model_validate(
        storage.download_json(result_reference)
    )

    assert result.schema_version == "1.0"
    assert result.claim_id == baseline.claim_id
    assert result.status == baseline.status

    assert result.duplicate_image_detected is (
        baseline.duplicate_image_detected
    )

    assert result.warnings == baseline.warnings

    if baseline.severity is not None:
        assert result.severity is not None

        assert result.severity.score == pytest.approx(
            baseline.severity.score,
            abs=0.001,
        )

        assert result.severity.level == (
            baseline.severity.level
        )

        assert result.severity.model_version == (
            baseline.severity.model_version
        )

        print(f"Severity: {result.severity.score:.4f}")

    else:
        assert result.severity is None

    if baseline.fraud is not None:
        assert result.fraud is not None

        assert result.fraud.score == pytest.approx(
            baseline.fraud.score,
            abs=0.001,
        )

        assert result.fraud.model_version == (
            baseline.fraud.model_version
        )

        print(f"Fraud: {result.fraud.score:.4f}")

    else:
        assert result.fraud is None

    if baseline.raw_result is not None:
        assert result.raw_result is not None
        assert result.raw_result.version_id
        assert storage.object_exists(result.raw_result)

        raw_response = storage.download_json(
            result.raw_result
        )

        assert raw_response["statusCode"] == 200

        raw_scoring = ScoringResult.model_validate_json(
            raw_response["body"]
        )

        assert raw_scoring.claim_id == result.claim_id
        assert raw_scoring.status == result.status
        assert raw_scoring.severity == result.severity
        assert raw_scoring.fraud == result.fraud

        assert raw_scoring.duplicate_image_detected is None

    else:
        assert result.raw_result is None

    elapsed = time.monotonic() - started_at

    output_path = (
        ARTIFACT_DIRECTORY
        / f"lambda_{scenario}.json"
    )

    output_path.write_text(
        json.dumps(
            {
                "scenario": scenario,
                "event": event,
                "adapter_output": output,
                "scoring_result": result.model_dump(
                    mode="json"
                ),
                "invocation_duration_seconds": (
                    invocation_elapsed
                ),
                "total_duration_seconds": elapsed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print(f"DEPLOYED SCORING LAMBDA PASSED: {scenario}")
    print("=" * 60)

    print(f"Status: {result.status.value}")
    print(f"Duplicate: {result.duplicate_image_detected}")
    print(f"Model processing: {result.processing_time_ms} ms")
    print(f"Lambda invocation: {invocation_elapsed:.2f}s")
    print(f"Total duration: {elapsed:.2f}s")
    print(f"Result key: {result_reference.key}")
    print(f"Result version: {result_reference.version_id}")
    print(f"Local artifact: {output_path}")
