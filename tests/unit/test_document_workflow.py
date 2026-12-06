import json

import pytest

from workflows.document_workflow import (
    build_document_workflow,
)

LAMBDA_ARN = (
    "arn:aws:lambda:us-east-1:123456789012:function:insurance-claims-document-processor"
)


@pytest.fixture
def workflow():
    return build_document_workflow(LAMBDA_ARN)


def test_workflow_start_state(workflow):
    assert workflow["StartAt"] == "StartDocumentAnalysis"


def test_default_workflow_timeout(workflow):
    assert workflow["TimeoutSeconds"] == 600


def test_custom_workflow_configuration():
    workflow = build_document_workflow(
        LAMBDA_ARN,
        poll_interval_seconds=5,
        workflow_timeout_seconds=300,
    )

    assert workflow["TimeoutSeconds"] == 300

    assert workflow["States"]["WaitForTextract"]["Seconds"] == 5


def test_empty_lambda_arn_rejected():
    with pytest.raises(ValueError, match="Lambda ARN"):
        build_document_workflow("")


@pytest.mark.parametrize("interval", [0, -1, -10])
def test_invalid_polling_interval(interval):
    with pytest.raises(ValueError, match="Polling interval"):
        build_document_workflow(
            LAMBDA_ARN,
            poll_interval_seconds=interval,
        )


@pytest.mark.parametrize("timeout", [0, 1, 3])
def test_invalid_workflow_timeout(timeout):
    with pytest.raises(ValueError, match="Workflow timeout"):
        build_document_workflow(
            LAMBDA_ARN,
            workflow_timeout_seconds=timeout,
        )


def test_start_task_configuration(workflow):
    task = workflow["States"]["StartDocumentAnalysis"]

    assert task["Type"] == "Task"
    assert task["Resource"] == LAMBDA_ARN

    assert task["Parameters"] == {
        "action": "start",
        "claim_id.$": "$.claim_id",
        "document.$": "$.document",
        "execution_id.$": "$$.Execution.Id",
    }

    assert task["ResultPath"] == "$.document_start"
    assert task["Next"] == "WaitForTextract"


def test_wait_state_configuration(workflow):
    state = workflow["States"]["WaitForTextract"]

    assert state["Type"] == "Wait"
    assert state["Seconds"] == 3
    assert state["Next"] == "PollDocumentAnalysis"


def test_poll_task_configuration(workflow):
    task = workflow["States"]["PollDocumentAnalysis"]

    assert task["Resource"] == LAMBDA_ARN

    assert task["Parameters"] == {
        "action": "poll",
        "job_id.$": "$.document_start.job_id",
    }

    assert task["ResultPath"] == "$.document_poll"
    assert task["Next"] == "CheckTextractStatus"


@pytest.mark.parametrize(
    ("status", "expected_state"),
    [
        ("IN_PROGRESS", "WaitForTextract"),
        ("SUCCEEDED", "FinalizeDocument"),
        ("PARTIAL_SUCCESS", "FinalizeDocument"),
        ("FAILED", "TextractJobFailed"),
    ],
)
def test_status_transitions(
    workflow,
    status,
    expected_state,
):
    choices = workflow["States"]["CheckTextractStatus"]["Choices"]

    choice = next(choice for choice in choices if choice["StringEquals"] == status)

    assert choice["Variable"] == "$.document_poll.status"
    assert choice["Next"] == expected_state


def test_unexpected_status_transition(workflow):
    state = workflow["States"]["CheckTextractStatus"]

    assert state["Default"] == "UnexpectedTextractStatus"


def test_finalize_task_configuration(workflow):
    task = workflow["States"]["FinalizeDocument"]

    assert task["Resource"] == LAMBDA_ARN

    assert task["Parameters"] == {
        "action": "finalize",
        "claim_id.$": "$.claim_id",
        "job_id.$": "$.document_start.job_id",
    }

    assert task["ResultPath"] == "$.document_output"

    assert task["Next"] == "DocumentProcessingSucceeded"


@pytest.mark.parametrize(
    "state_name",
    [
        "StartDocumentAnalysis",
        "PollDocumentAnalysis",
    ],
)
def test_transient_retry_policy(workflow, state_name):
    task = workflow["States"][state_name]

    retry = task["Retry"][0]

    assert "Lambda.ServiceException" in retry["ErrorEquals"]

    assert "Lambda.TooManyRequestsException" in retry["ErrorEquals"]

    assert "States.ALL" not in retry["ErrorEquals"]

    assert retry["MaxAttempts"] == 3
    assert retry["IntervalSeconds"] == 2
    assert retry["BackoffRate"] == 2.0


def test_finalize_has_no_automatic_retry(workflow):
    task = workflow["States"]["FinalizeDocument"]

    assert "Retry" not in task


@pytest.mark.parametrize(
    "state_name",
    [
        "StartDocumentAnalysis",
        "PollDocumentAnalysis",
        "FinalizeDocument",
    ],
)
def test_task_failure_handling(workflow, state_name):
    task = workflow["States"][state_name]

    assert task["TimeoutSeconds"] == 190

    catch = task["Catch"][0]

    assert catch["ErrorEquals"] == ["States.ALL"]
    assert catch["ResultPath"] == "$.error"

    assert catch["Next"] == "DocumentProcessingFailed"


def test_success_state(workflow):
    state = workflow["States"]["DocumentProcessingSucceeded"]

    assert state["Type"] == "Succeed"

    assert state["OutputPath"] == "$.document_output"


@pytest.mark.parametrize(
    "state_name",
    [
        "TextractJobFailed",
        "UnexpectedTextractStatus",
        "DocumentProcessingFailed",
    ],
)
def test_failure_states(workflow, state_name):
    state = workflow["States"][state_name]

    assert state["Type"] == "Fail"
    assert state["Error"]
    assert state["Cause"]


def test_all_state_transitions_reference_existing_states(
    workflow,
):
    states = workflow["States"]

    assert workflow["StartAt"] in states

    for state in states.values():
        if "Next" in state:
            assert state["Next"] in states

        if "Default" in state:
            assert state["Default"] in states

        for choice in state.get("Choices", []):
            assert choice["Next"] in states

        for catch in state.get("Catch", []):
            assert catch["Next"] in states


def test_workflow_is_json_serializable(workflow):
    serialized = json.dumps(workflow)

    assert json.loads(serialized) == workflow


def test_workflow_definitions_are_independent():
    first = build_document_workflow(LAMBDA_ARN)
    second = build_document_workflow(LAMBDA_ARN)

    first["States"]["WaitForTextract"]["Seconds"] = 99

    assert second["States"]["WaitForTextract"]["Seconds"] == 3
