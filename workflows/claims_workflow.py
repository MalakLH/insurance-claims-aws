
"""Complete multimodal insurance claim processing workflow."""

from typing import Any

from workflows.document_workflow import (
    build_document_workflow,
    build_lambda_retry_policy,
)

DEFAULT_POLL_INTERVAL_SECONDS = 3
DEFAULT_MAX_POLLS = 150
DEFAULT_WORKFLOW_TIMEOUT_SECONDS = 1800


def task(
    resource: str,
    parameters: dict[str, Any],
    result_path: str,
    next_state: str,
    timeout: int = 70,
    retry: bool = False,
    catch: bool = False,
) -> dict[str, Any]:
    state = {
        "Type": "Task",
        "Resource": resource,
        "Parameters": parameters,
        "ResultPath": result_path,
        "TimeoutSeconds": timeout,
        "Next": next_state,
    }

    if retry:
        state["Retry"] = build_lambda_retry_policy()

    if catch:
        state["Catch"] = [
            {
                "ErrorEquals": ["States.ALL"],
                "ResultPath": "$.error",
                "Next": "RecordWorkflowFailure",
            }
        ]

    return state


def add_poll_limit(
    states: dict[str, Any],
    *,
    start_state: str,
    wait_state: str,
    max_polls: int,
    error_name: str,
    prefix: str,
) -> None:
    """Bound polling using branch-specific state names."""

    initialize_state = f"{prefix}InitializePollCounter"
    check_state = f"{prefix}CheckPollLimit"
    increment_state = f"{prefix}IncrementPollCounter"
    exceeded_state = f"{prefix}PollingLimitExceeded"

    states[start_state]["Next"] = initialize_state

    states[initialize_state] = {
        "Type": "Pass",
        "Result": {"count": 0},
        "ResultPath": "$.poll_counter",
        "Next": check_state,
    }

    states[check_state] = {
        "Type": "Choice",
        "Choices": [
            {
                "Variable": "$.poll_counter.count",
                "NumericGreaterThanEquals": max_polls,
                "Next": exceeded_state,
            }
        ],
        "Default": increment_state,
    }

    states[increment_state] = {
        "Type": "Pass",
        "Parameters": {
            "count.$": (
                "States.MathAdd($.poll_counter.count, 1)"
            ),
        },
        "ResultPath": "$.poll_counter",
        "Next": wait_state,
    }

    states[exceeded_state] = {
        "Type": "Fail",
        "Error": error_name,
        "Cause": "Maximum polling attempts exceeded",
    }



def build_document_branch(
    document_lambda_arn: str,
    poll_interval_seconds: int,
    max_polls: int,
) -> dict[str, Any]:
    definition = build_document_workflow(
        document_lambda_arn=document_lambda_arn,
        poll_interval_seconds=poll_interval_seconds,
    )

    states = definition["States"]

    states["StartDocumentAnalysis"]["Parameters"][
        "document.$"
    ] = "$.processing.document"

    add_poll_limit(
        states,
        start_state="StartDocumentAnalysis",
        wait_state="WaitForTextract",
        max_polls=max_polls,
        error_name="DocumentPollingLimitExceeded",
        prefix="Document",
    )

    for choice in states["CheckTextractStatus"]["Choices"]:
        if choice["StringEquals"] == "IN_PROGRESS":
            choice["Next"] = "DocumentCheckPollLimit"

    states["FinalizeDocument"]["ResultSelector"] = {
        "status.$": "$.status",
        "result_reference.$": "$.result_reference",
    }

    return {
        "StartAt": definition["StartAt"],
        "States": states,
    }


def build_vision_branch(
    vision_lambda_arn: str,
    poll_interval_seconds: int,
    max_polls: int,
) -> dict[str, Any]:
    states = {
        "StartVisionInference": task(
            resource=vision_lambda_arn,
            parameters={
                "action": "start",
                "claim_id.$": "$.claim_id",
                "images.$": "$.processing.images",
                "execution_id.$": "$$.Execution.Id",
            },
            result_path="$.vision_start",
            next_state="WaitForVision",
        ),
        "WaitForVision": {
            "Type": "Wait",
            "Seconds": poll_interval_seconds,
            "Next": "PollVisionInference",
        },
        "PollVisionInference": task(
            resource=vision_lambda_arn,
            parameters={
                "action": "poll",
                "output_location.$": (
                    "$.vision_start.output_location"
                ),
                "failure_location.$": (
                    "$.vision_start.failure_location"
                ),
            },
            result_path="$.vision_poll",
            next_state="CheckVisionStatus",
            retry=True,
        ),
        "CheckVisionStatus": {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": "$.vision_poll.status",
                    "StringEquals": "IN_PROGRESS",
                    "Next": "VisionCheckPollLimit",
                },
                {
                    "Variable": "$.vision_poll.status",
                    "StringEquals": "SUCCEEDED",
                    "Next": "FinalizeVision",
                },
                {
                    "Variable": "$.vision_poll.status",
                    "StringEquals": "FAILED",
                    "Next": "VisionInferenceFailed",
                },
            ],
            "Default": "UnexpectedVisionStatus",
        },
        "FinalizeVision": task(
            resource=vision_lambda_arn,
            parameters={
                "action": "finalize",
                "claim_id.$": "$.claim_id",
                "images.$": "$.processing.images",
                "inference_id.$": (
                    "$.vision_start.inference_id"
                ),
                "output_reference.$": (
                    "$.vision_poll.output_reference"
                ),
                "output_location.$": (
                    "$.vision_start.output_location"
                ),
            },
            result_path="$.vision_output",
            next_state="VisionProcessingSucceeded",
        ),
        "VisionProcessingSucceeded": {
            "Type": "Succeed",
            "OutputPath": "$.vision_output",
        },
        "VisionInferenceFailed": {
            "Type": "Fail",
            "Error": "VisionInferenceFailed",
            "Cause": "SageMaker asynchronous inference failed",
        },
        "UnexpectedVisionStatus": {
            "Type": "Fail",
            "Error": "UnexpectedVisionStatus",
            "Cause": "Unsupported vision inference status",
        },
    }

    add_poll_limit(
    states,
    start_state="StartVisionInference",
    wait_state="WaitForVision",
    max_polls=max_polls,
    error_name="VisionPollingLimitExceeded",
    prefix="Vision",
)

    return {
        "StartAt": "StartVisionInference",
        "States": states,
    }


def build_claims_workflow(
    document_lambda_arn: str,
    vision_lambda_arn: str,
    scoring_lambda_arn: str,
    finalization_lambda_arn: str,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    max_polls: int = DEFAULT_MAX_POLLS,
    workflow_timeout_seconds: int = (
        DEFAULT_WORKFLOW_TIMEOUT_SECONDS
    ),
) -> dict[str, Any]:
    """Build the complete insurance claims ASL definition."""

    arns = (
        document_lambda_arn,
        vision_lambda_arn,
        scoring_lambda_arn,
        finalization_lambda_arn,
    )

    if any(not arn.strip() for arn in arns):
        raise ValueError("All Lambda ARNs are required")

    if poll_interval_seconds <= 0:
        raise ValueError("Polling interval must be positive")

    if max_polls <= 0:
        raise ValueError("Maximum polls must be positive")

    if (
        workflow_timeout_seconds
        <= poll_interval_seconds * max_polls
    ):
        raise ValueError(
            "Workflow timeout must exceed polling wait budget"
        )

    return {
        "Comment": (
            "Multimodal insurance claims automation: "
            "Textract, SageMaker, scoring and routing"
        ),
        "StartAt": "MarkClaimProcessing",
        "TimeoutSeconds": workflow_timeout_seconds,
        "States": {
            "MarkClaimProcessing": task(
                resource=finalization_lambda_arn,
                parameters={
                    "action": "start_processing",
                    "claim_id.$": "$.claim_id",
                    "manifest_reference.$": (
                        "$.manifest_reference"
                    ),
                    "execution_arn.$": "$$.Execution.Id",
                },
                result_path="$.processing",
                next_state="ProcessEvidence",
                retry=True,
            ),
            "ProcessEvidence": {
                "Type": "Parallel",
                "Branches": [
                    build_document_branch(
                        document_lambda_arn,
                        poll_interval_seconds,
                        max_polls,
                    ),
                    build_vision_branch(
                        vision_lambda_arn,
                        poll_interval_seconds,
                        max_polls,
                    ),
                ],
                "ResultPath": "$.evidence",
                "Catch": [
                    {
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error",
                        "Next": "RecordWorkflowFailure",
                    }
                ],
                "Next": "ScoreClaim",
            },
            "ScoreClaim": task(
                resource=scoring_lambda_arn,
                parameters={
                    "action": "score",
                    "claim_id.$": "$.claim_id",
                    "document_reference.$": (
                        "$.evidence[0].result_reference"
                    ),
                    "vision_reference.$": (
                        "$.evidence[1].result_reference"
                    ),
                    "images.$": "$.processing.images",
                },
                result_path="$.scoring",
                next_state="FinalizeClaim",
                timeout=190,
                catch=True,
            ),
            "FinalizeClaim": task(
                resource=finalization_lambda_arn,
                parameters={
                    "action": "finalize",
                    "claim_id.$": "$.claim_id",
                    "execution_arn.$": "$$.Execution.Id",
                    "document_reference.$": (
                        "$.evidence[0].result_reference"
                    ),
                    "vision_reference.$": (
                        "$.evidence[1].result_reference"
                    ),
                    "scoring_reference.$": (
                        "$.scoring.result_reference"
                    ),
                },
                result_path="$.finalization",
                next_state="ClaimProcessingSucceeded",
                retry=True,
                catch=True,
            ),
            "ClaimProcessingSucceeded": {
                "Type": "Succeed",
                "OutputPath": "$.finalization",
            },
            "RecordWorkflowFailure": task(
                resource=finalization_lambda_arn,
                parameters={
                    "action": "fail",
                    "claim_id.$": "$.claim_id",
                    "execution_arn.$": "$$.Execution.Id",
                    "error_code.$": "$.error.Error",
                    "error_message.$": (
                        "States.JsonToString($.error)"
                    ),
                },
                result_path="$.failure",
                next_state="CheckFailureRecorded",
                retry=True,
            ),
            "CheckFailureRecorded": {
                "Type": "Choice",
                "Choices": [
                    {
                        "Variable": "$.failure.failure_recorded",
                        "BooleanEquals": True,
                        "Next": "ClaimProcessingFailed",
                    }
                ],
                "Default": "DecisionAlreadyCommitted",
            },
            "DecisionAlreadyCommitted": {
                "Type": "Succeed",
                "OutputPath": "$.failure",
            },
            "ClaimProcessingFailed": {
                "Type": "Fail",
                "Error": "ClaimProcessingFailed",
                "Cause": "Claim processing failure was recorded",
            },
        },
    }
