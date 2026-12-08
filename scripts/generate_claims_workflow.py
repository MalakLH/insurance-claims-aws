
"""Generate the complete AWS Step Functions definition."""

import json
from pathlib import Path

from src.core.aws import get_aws_client
from workflows.claims_workflow import build_claims_workflow

OUTPUT_PATH = Path(
    "artifacts/workflows/claims_workflow.json"
)


def get_lambda_arn(function_name: str) -> str:
    response = get_aws_client("lambda").get_function_configuration(
        FunctionName=function_name,
    )

    if response["State"] != "Active":
        raise RuntimeError(
            f"Lambda is not active: {function_name}"
        )

    return response["FunctionArn"]


def main() -> None:
    definition = build_claims_workflow(
        document_lambda_arn=get_lambda_arn(
            "insurance-claims-document-processor"
        ),
        vision_lambda_arn=get_lambda_arn(
            "insurance-claims-vision-orchestrator"
        ),
        scoring_lambda_arn=get_lambda_arn(
            "insurance-claims-scoring-orchestrator"
        ),
        finalization_lambda_arn=get_lambda_arn(
            "insurance-claims-finalization"
        ),
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(definition, indent=2),
        encoding="utf-8",
    )

    print(f"Workflow definition: {OUTPUT_PATH}")
    print(f"Top-level states: {len(definition['States'])}")


if __name__ == "__main__":
    main()
