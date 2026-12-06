from aws_cdk import CfnOutput, Stack, Tags
from aws_cdk import aws_events as events
from aws_cdk import aws_lambda as lambda_
from constructs import Construct


class IngestionStack(Stack):
    """Event-driven claim ingestion infrastructure."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        claims_bucket: str,
        claims_table: str,
        state_machine_arn: str,
        ingestion_code_key: str,
        ingestion_code_version: str,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ----------------------------------------------
        # 1. Ingestion Lambda
        # ----------------------------------------------

        self.ingestion_function = lambda_.CfnFunction(
            self,
            "IngestionFunction",
            function_name="insurance-claims-ingestion",
            description="Validate and register insurance claims",
            runtime="python3.13",
            handler="src.ingestion.handler.lambda_handler",
            role=lab_role_arn,
            architectures=["x86_64"],
            memory_size=512,
            timeout=60,
            code=lambda_.CfnFunction.CodeProperty(
                s3_bucket=claims_bucket,
                s3_key=ingestion_code_key,
                s3_object_version=ingestion_code_version,
            ),
            environment=lambda_.CfnFunction.EnvironmentProperty(
                variables={
                    "CLAIMS_BUCKET": claims_bucket,
                    "CLAIMS_TABLE": claims_table,
                    "CLAIMS_STATE_MACHINE_ARN": state_machine_arn,
                    "ENVIRONMENT": "dev",
                    "LOG_LEVEL": "INFO",
                }
            ),
        )

        # ----------------------------------------------
        # 2. EventBridge rule
        # ----------------------------------------------

        self.manifest_rule = events.CfnRule(
            self,
            "ManifestUploadRule",
            name="insurance-claims-manifest-upload",
            description="Trigger ingestion on manifest uploads",
            state="ENABLED",
            event_pattern={
                "source": ["aws.s3"],
                "detail-type": ["Object Created"],
                "detail": {
                    "bucket": {
                        "name": [claims_bucket],
                    },
                    "object": {
                        "key": [
                            {
                                "wildcard": "claims/*/manifest.json",
                            }
                        ],
                    },
                },
            },
            targets=[
                events.CfnRule.TargetProperty(
                    id="IngestionLambda",
                    arn=self.ingestion_function.attr_arn,
                    retry_policy=events.CfnRule.RetryPolicyProperty(
                        maximum_event_age_in_seconds=3600,
                        maximum_retry_attempts=3,
                    ),
                )
            ],
        )

        # ----------------------------------------------
        # 3. Invocation permission
        # ----------------------------------------------

        self.invocation_permission = lambda_.CfnPermission(
            self,
            "AllowEventBridgeInvocation",
            action="lambda:InvokeFunction",
            function_name=self.ingestion_function.ref,
            principal="events.amazonaws.com",
            source_arn=self.manifest_rule.attr_arn,
        )

        # ----------------------------------------------
        # 4. Tags
        # ----------------------------------------------

        Tags.of(self).add("Project", "insurance-claims")
        Tags.of(self).add("Environment", "dev")
        Tags.of(self).add("ManagedBy", "CDK")

        # ----------------------------------------------
        # 5. Outputs
        # ----------------------------------------------

        CfnOutput(
            self,
            "IngestionFunctionName",
            value=self.ingestion_function.ref,
        )

        CfnOutput(
            self,
            "IngestionFunctionArn",
            value=self.ingestion_function.attr_arn,
        )

        CfnOutput(
            self,
            "ManifestUploadRuleName",
            value=self.manifest_rule.ref,
        )

        CfnOutput(
            self,
            "ManifestUploadRuleArn",
            value=self.manifest_rule.attr_arn,
        )
