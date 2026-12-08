import json

from aws_cdk import CfnOutput, Stack, Tags
from aws_cdk import aws_stepfunctions as sfn
from constructs import Construct

from workflows.document_workflow import (
    build_document_workflow,
)


class OrchestrationStack(Stack):
    """Workflow orchestration infrastructure."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        document_lambda_arn: str,
        **kwargs,
    ) -> None:
        super().__init__(
            scope,
            construct_id,
            **kwargs,
        )

        definition = build_document_workflow(
            document_lambda_arn=document_lambda_arn,
        )

        self.document_state_machine = sfn.CfnStateMachine(
            self,
            "DocumentStateMachine",
            state_machine_name=("insurance-claims-document-workflow"),
            state_machine_type="STANDARD",
            role_arn=lab_role_arn,
            definition_string=json.dumps(definition),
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
