
import json

from aws_cdk import CfnOutput, Stack, Tags
from aws_cdk import aws_stepfunctions as sfn
from constructs import Construct

from workflows.claims_workflow import build_claims_workflow
from workflows.document_workflow import build_document_workflow


class OrchestrationStack(Stack):
    """Workflow orchestration infrastructure."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        document_lambda_arn: str,
        vision_lambda_arn: str | None = None,
        scoring_lambda_arn: str | None = None,
        finalization_lambda_arn: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            scope,
            construct_id,
            **kwargs,
        )

        # Preserve the existing document-only workflow.
        document_definition = build_document_workflow(
            document_lambda_arn=document_lambda_arn,
        )

        self.document_state_machine = sfn.CfnStateMachine(
            self,
            "DocumentStateMachine",
            state_machine_name=(
                "insurance-claims-document-workflow"
            ),
            state_machine_type="STANDARD",
            role_arn=lab_role_arn,
            definition_string=json.dumps(
                document_definition
            ),
        )

        CfnOutput(
            self,
            "DocumentStateMachineName",
            value="insurance-claims-document-workflow",
        )

        CfnOutput(
            self,
            "DocumentStateMachineArn",
            value=self.document_state_machine.attr_arn,
        )

        # Deploy the complete multimodal workflow.
        self.claims_state_machine = None

        additional_arns = (
            vision_lambda_arn,
            scoring_lambda_arn,
            finalization_lambda_arn,
        )

        if any(additional_arns):
            if not (
                vision_lambda_arn
                and scoring_lambda_arn
                and finalization_lambda_arn
            ):
                raise ValueError(
                    "Complete workflow requires vision, "
                    "scoring and finalization Lambda ARNs"
                )

            claims_definition = build_claims_workflow(
                document_lambda_arn=document_lambda_arn,
                vision_lambda_arn=vision_lambda_arn,
                scoring_lambda_arn=scoring_lambda_arn,
                finalization_lambda_arn=(
                    finalization_lambda_arn
                ),
            )

            self.claims_state_machine = (
                sfn.CfnStateMachine(
                    self,
                    "ClaimsStateMachine",
                    state_machine_name=(
                        "insurance-claims-workflow"
                    ),
                    state_machine_type="STANDARD",
                    role_arn=lab_role_arn,
                    definition_string=json.dumps(
                        claims_definition
                    ),
                )
            )

            CfnOutput(
                self,
                "ClaimsStateMachineName",
                value="insurance-claims-workflow",
            )

            CfnOutput(
                self,
                "ClaimsStateMachineArn",
                value=self.claims_state_machine.attr_arn,
            )

        Tags.of(self).add(
            "Project",
            "insurance-claims",
        )

        Tags.of(self).add(
            "Environment",
            "dev",
        )

        Tags.of(self).add(
            "ManagedBy",
            "CDK",
        )
