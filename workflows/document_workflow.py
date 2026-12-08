from typing import Any

DEFAULT_POLL_INTERVAL_SECONDS = 3
DEFAULT_WORKFLOW_TIMEOUT_SECONDS = 600
LAMBDA_TASK_TIMEOUT_SECONDS = 190

LAMBDA_RETRYABLE_ERRORS = [
    "Lambda.ServiceException",
    "Lambda.AWSLambdaException",
    "Lambda.SdkClientException",
    "Lambda.TooManyRequestsException",
]


def build_lambda_retry_policy() -> list[dict[str, Any]]:
    """Retry selected transient Lambda service errors."""
    return [
        {
            "ErrorEquals": LAMBDA_RETRYABLE_ERRORS.copy(),
            "IntervalSeconds": 2,
            "MaxAttempts": 3,
            "BackoffRate": 2.0,
        }
    ]


def build_task_catch_policy() -> list[dict[str, Any]]:
    """Preserve task errors before transitioning to failure."""
    return [
        {
            "ErrorEquals": ["States.ALL"],
            "ResultPath": "$.error",
            "Next": "DocumentProcessingFailed",
        }
    ]


def build_document_workflow(
    document_lambda_arn: str,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    workflow_timeout_seconds: int = DEFAULT_WORKFLOW_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Build the ASL definition for document processing."""

    if not document_lambda_arn.strip():
        raise ValueError("Document Lambda ARN is required")

    if poll_interval_seconds <= 0:
        raise ValueError("Polling interval must be positive")

    if workflow_timeout_seconds <= poll_interval_seconds:
        raise ValueError("Workflow timeout must exceed the polling interval")

    return {
        "Comment": (
            "Asynchronous insurance claim document processing "
            "using Lambda and Amazon Textract"
        ),
        "StartAt": "StartDocumentAnalysis",
        "TimeoutSeconds": workflow_timeout_seconds,
        "States": {
            "StartDocumentAnalysis": {
                "Type": "Task",
                "Resource": document_lambda_arn,
                "Parameters": {
                    "action": "start",
                    "claim_id.$": "$.claim_id",
                    "document.$": "$.document",
                    "execution_id.$": "$$.Execution.Id",
                },
                "ResultPath": "$.document_start",
                "TimeoutSeconds": LAMBDA_TASK_TIMEOUT_SECONDS,
                "Retry": build_lambda_retry_policy(),
                "Catch": build_task_catch_policy(),
                "Next": "WaitForTextract",
            },
            "WaitForTextract": {
                "Type": "Wait",
                "Seconds": poll_interval_seconds,
                "Next": "PollDocumentAnalysis",
            },
            "PollDocumentAnalysis": {
                "Type": "Task",
                "Resource": document_lambda_arn,
                "Parameters": {
                    "action": "poll",
                    "job_id.$": "$.document_start.job_id",
                },
                "ResultPath": "$.document_poll",
                "TimeoutSeconds": LAMBDA_TASK_TIMEOUT_SECONDS,
                "Retry": build_lambda_retry_policy(),
                "Catch": build_task_catch_policy(),
                "Next": "CheckTextractStatus",
            },
            "CheckTextractStatus": {
                "Type": "Choice",
                "Choices": [
                    {
                        "Variable": "$.document_poll.status",
                        "StringEquals": "IN_PROGRESS",
                        "Next": "WaitForTextract",
                    },
                    {
                        "Variable": "$.document_poll.status",
                        "StringEquals": "SUCCEEDED",
                        "Next": "FinalizeDocument",
                    },
                    {
                        "Variable": "$.document_poll.status",
                        "StringEquals": "PARTIAL_SUCCESS",
                        "Next": "FinalizeDocument",
                    },
                    {
                        "Variable": "$.document_poll.status",
                        "StringEquals": "FAILED",
                        "Next": "TextractJobFailed",
                    },
                ],
                "Default": "UnexpectedTextractStatus",
            },
            "FinalizeDocument": {
                "Type": "Task",
                "Resource": document_lambda_arn,
                "Parameters": {
                    "action": "finalize",
                    "claim_id.$": "$.claim_id",
                    "job_id.$": "$.document_start.job_id",
                },
                "ResultPath": "$.document_output",
                "TimeoutSeconds": LAMBDA_TASK_TIMEOUT_SECONDS,
                "Catch": build_task_catch_policy(),
                "Next": "DocumentProcessingSucceeded",
            },
            "DocumentProcessingSucceeded": {
                "Type": "Succeed",
                "OutputPath": "$.document_output",
            },
            "TextractJobFailed": {
                "Type": "Fail",
                "Error": "TextractJobFailed",
                "Cause": "Amazon Textract document analysis failed",
            },
            "UnexpectedTextractStatus": {
                "Type": "Fail",
                "Error": "UnexpectedTextractStatus",
                "Cause": "Textract returned an unsupported job status",
            },
            "DocumentProcessingFailed": {
                "Type": "Fail",
                "Error": "DocumentProcessingFailed",
                "Cause": "A document processing Lambda task failed",
            },
        },
    }
