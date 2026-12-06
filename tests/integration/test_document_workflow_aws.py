import json
import time
from pathlib import Path
from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

DATASET_DIR = Path("data/generated/dataset")
OUTPUT_DIR = Path("data/generated/workflow_smoke")

POLL_INTERVAL_SECONDS = 3
EXECUTION_TIMEOUT_SECONDS = 660

TERMINAL_STATUSES = {
    "SUCCEEDED",
    "FAILED",
    "TIMED_OUT",
    "ABORTED",
    "PENDING_REDRIVE",
}


def find_complete_claim():
    for path in sorted((DATASET_DIR / "claims").glob("*/ground_truth.json")):
        ground_truth = json.loads(path.read_text(encoding="utf-8"))

        if ground_truth["scenario"] == "complete":
            return path.parent, ground_truth

    raise AssertionError("No complete synthetic claim found")


def wait_for_execution(client, execution_arn):
    deadline = time.monotonic() + EXECUTION_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        response = client.describe_execution(executionArn=execution_arn)

        status = response["status"]

        print("Execution status:", status)

        if status in TERMINAL_STATUSES:
            return response

        assert status == "RUNNING", response

        remaining = deadline - time.monotonic()

        if remaining > 0:
            time.sleep(min(POLL_INTERVAL_SECONDS, remaining))

    pytest.fail(
        f"Execution did not complete within "
        f"{EXECUTION_TIMEOUT_SECONDS} seconds: "
        f"{execution_arn}"
    )


def get_execution_events(client, execution_arn):
    paginator = client.get_paginator("get_execution_history")

    events = []

    for page in paginator.paginate(
        executionArn=execution_arn,
        includeExecutionData=True,
    ):
        events.extend(page["events"])

    return events


def save_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


def test_deployed_document_workflow():
    started_at = time.perf_counter()

    settings = get_settings()

    state_machine_arn = settings.claims_state_machine_arn

    assert state_machine_arn, "CLAIMS_STATE_MACHINE_ARN is not configured"

    storage = S3Storage()
    sfn = get_aws_client("stepfunctions")

    claim_dir, ground_truth = find_complete_claim()

    source_claim_id = ground_truth["claim_id"]

    run_id = uuid4().hex

    claim_id = f"SMOKE-{run_id}"

    execution_name = f"document-smoke-{run_id}"

    document_path = claim_dir / "claim.pdf"

    assert document_path.is_file()

    output_dir = OUTPUT_DIR / execution_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 1. Verify the deployed state machine
    # --------------------------------------------------

    machine = sfn.describe_state_machine(stateMachineArn=state_machine_arn)

    assert machine["status"] == "ACTIVE"
    assert machine["type"] == "STANDARD"

    print("\n--- State machine ---")
    print("Name:", machine["name"])
    print("Status:", machine["status"])
    print("Type:", machine["type"])

    # --------------------------------------------------
    # 2. Upload the input document
    # --------------------------------------------------

    document = storage.upload_file(
        document_path,
        f"smoke/workflows/{run_id}/claim.pdf",
    )

    assert document.version_id is not None
    assert storage.object_exists(document)

    print("\n--- Uploaded document ---")
    print("Source claim:", source_claim_id)
    print("Test claim:", claim_id)
    print("S3 URI:", document.uri)

    workflow_input = {
        "claim_id": claim_id,
        "document": document.model_dump(mode="json"),
    }

    save_json(
        output_dir / "workflow_input.json",
        workflow_input,
    )

    serialized_input = json.dumps(
        workflow_input,
        sort_keys=True,
    )

    # --------------------------------------------------
    # 3. Start the real Step Functions execution
    # --------------------------------------------------

    execution = sfn.start_execution(
        stateMachineArn=state_machine_arn,
        name=execution_name,
        input=serialized_input,
    )

    execution_arn = execution["executionArn"]

    save_json(
        output_dir / "start_execution.json",
        execution,
    )

    print("\n--- Workflow execution ---")
    print("Execution ARN:", execution_arn)

    # --------------------------------------------------
    # 4. Wait for the workflow to finish
    # --------------------------------------------------

    final_execution = wait_for_execution(
        sfn,
        execution_arn,
    )

    save_json(
        output_dir / "execution_details.json",
        final_execution,
    )

    # --------------------------------------------------
    # 5. Retrieve execution history
    # --------------------------------------------------

    events = get_execution_events(
        sfn,
        execution_arn,
    )

    save_json(
        output_dir / "execution_history.json",
        events,
    )

    entered_states = [
        event["stateEnteredEventDetails"]["name"]
        for event in events
        if "stateEnteredEventDetails" in event
    ]

    print("\n--- Execution history ---")

    for state in entered_states:
        print("Entered:", state)

    assert final_execution["status"] == "SUCCEEDED", (
        f"Workflow failed: "
        f"{final_execution.get('error')} — "
        f"{final_execution.get('cause')}. "
        f"See {output_dir}"
    )

    assert events[-1]["type"] == "ExecutionSucceeded"

    required_states = [
        "StartDocumentAnalysis",
        "WaitForTextract",
        "PollDocumentAnalysis",
        "CheckTextractStatus",
        "FinalizeDocument",
        "DocumentProcessingSucceeded",
    ]

    for state in required_states:
        assert state in entered_states

    state_positions = [entered_states.index(state) for state in required_states]

    assert state_positions == sorted(state_positions)

    assert entered_states.count("StartDocumentAnalysis") == 1

    assert entered_states.count("FinalizeDocument") == 1

    poll_count = entered_states.count("PollDocumentAnalysis")

    assert poll_count >= 1

    # --------------------------------------------------
    # 6. Validate the workflow output
    # --------------------------------------------------

    workflow_output = json.loads(final_execution["output"])

    save_json(
        output_dir / "workflow_output.json",
        workflow_output,
    )

    assert workflow_output["claim_id"] == claim_id
    assert workflow_output["status"] == "success"

    job_id = workflow_output["job_id"]

    result = DocumentResult.model_validate(workflow_output["document_result"])

    assert result.claim_id == claim_id
    assert result.status.value == "success"

    print("\n--- Document result ---")
    print("Textract job:", job_id)
    print("Status:", result.status.value)
    print("Confidence:", result.overall_confidence)
    print("Missing fields:", result.missing_fields)
    print("Warnings:", result.warnings)

    # --------------------------------------------------
    # 7. Verify normalized result persistence
    # --------------------------------------------------

    result_reference = S3ObjectReference.model_validate(
        workflow_output["result_reference"]
    )

    expected_prefix = f"claims/{claim_id}/results/documents/{job_id}"

    assert result_reference.bucket == document.bucket
    assert result_reference.version_id is not None

    assert result_reference.key == (f"{expected_prefix}/document_result.json")

    assert storage.object_exists(result_reference)

    persisted_result = storage.download_json(result_reference)

    assert persisted_result == result.model_dump(mode="json")

    # --------------------------------------------------
    # 8. Verify raw Textract result persistence
    # --------------------------------------------------

    assert result.raw_result is not None

    raw_reference = result.raw_result

    assert raw_reference.bucket == document.bucket
    assert raw_reference.version_id is not None

    assert raw_reference.key == (f"{expected_prefix}/raw_textract.json")

    assert storage.object_exists(raw_reference)

    raw_responses = storage.download_json(raw_reference)

    assert isinstance(raw_responses, list)
    assert raw_responses

    assert raw_responses[0]["JobStatus"] == "SUCCEEDED"

    block_count = sum(len(response.get("Blocks", [])) for response in raw_responses)

    assert block_count > 0

    save_json(
        output_dir / "raw_textract.json",
        raw_responses,
    )

    save_json(
        output_dir / "document_result.json",
        persisted_result,
    )

    print("\n--- S3 persistence ---")
    print("Raw result:", raw_reference.uri)
    print("Normalized result:", result_reference.uri)
    print("Total blocks:", block_count)

    # --------------------------------------------------
    # 9. Compare against ground truth
    # --------------------------------------------------

    actual_fields = result.fields.model_dump(mode="json")

    expected_fields = ground_truth["fields"]

    matches = 0

    print("\n--- Field comparison ---")

    for field, expected_value in expected_fields.items():
        actual_value = actual_fields.get(field)

        matched = actual_value == expected_value

        if matched:
            matches += 1

        print(
            f"{'MATCH' if matched else 'DIFF'} "
            f"{field}: "
            f"expected={expected_value!r}, "
            f"actual={actual_value!r}"
        )

    # --------------------------------------------------
    # 10. Measure workflow performance
    # --------------------------------------------------

    workflow_duration_ms = round(
        (final_execution["stopDate"] - final_execution["startDate"]).total_seconds()
        * 1000
    )

    total_duration_ms = round((time.perf_counter() - started_at) * 1000)

    summary = {
        "source_claim_id": source_claim_id,
        "claim_id": claim_id,
        "execution_arn": execution_arn,
        "state_machine_arn": state_machine_arn,
        "execution_status": final_execution["status"],
        "document_status": result.status.value,
        "textract_job_id": job_id,
        "poll_count": poll_count,
        "history_event_count": len(events),
        "entered_states": entered_states,
        "exact_matches": matches,
        "total_fields": len(expected_fields),
        "overall_confidence": result.overall_confidence,
        "missing_fields": result.missing_fields,
        "warnings": result.warnings,
        "textract_block_count": block_count,
        "raw_persistence_verified": True,
        "result_persistence_verified": True,
        "workflow_duration_ms": workflow_duration_ms,
        "document_processing_ms": (result.processing_time_ms),
        "total_duration_ms": total_duration_ms,
        "result_reference": result_reference.model_dump(mode="json"),
    }

    save_json(
        output_dir / "evaluation_summary.json",
        summary,
    )

    print("\n--- Workflow integration summary ---")
    print("Execution:", final_execution["status"])
    print("Polling iterations:", poll_count)
    print("History events:", len(events))

    print(
        "Exact matches:",
        f"{matches}/{len(expected_fields)}",
    )

    print("Confidence:", result.overall_confidence)
    print("Workflow duration:", workflow_duration_ms, "ms")
    print("Total test duration:", total_duration_ms, "ms")
    print("Artifacts:", output_dir)

    # --------------------------------------------------
    # 11. Final quality assertions
    # --------------------------------------------------

    assert actual_fields == expected_fields
    assert matches == len(expected_fields)
    assert result.missing_fields == []
    assert result.warnings == []
    assert result.overall_confidence is not None
    assert result.overall_confidence >= 0.95
