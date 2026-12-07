from aws_cdk import CfnOutput, Stack, Tags
from aws_cdk import aws_apigatewayv2 as apigateway
from aws_cdk import aws_lambda as lambda_
from constructs import Construct

API_ROUTES = (
    "POST /claims/uploads",
    "POST /claims/{claim_id}/submit",
    "GET /claims",
    "GET /claims/{claim_id}",
    "GET /claims/{claim_id}/results",
    "POST /claims/{claim_id}/review",
    "GET /claims/{claim_id}/review",
)


class ApiStack(Stack):
    """HTTP API for insurance claim submission and review."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        claims_bucket: str,
        claims_table: str,
        submission_code_key: str,
        submission_code_version: str,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ----------------------------------------------
        # 1. Submission Lambda
        # ----------------------------------------------

        self.submission_function = lambda_.CfnFunction(
            self,
            "SubmissionFunction",
            function_name="insurance-claims-submission",
            description="Claim submission and review HTTP API",
            runtime="python3.13",
            handler="src.submission.handler.lambda_handler",
            role=lab_role_arn,
            architectures=["x86_64"],
            memory_size=512,
            timeout=28,
            code=lambda_.CfnFunction.CodeProperty(
                s3_bucket=claims_bucket,
                s3_key=submission_code_key,
                s3_object_version=submission_code_version,
            ),
            environment=lambda_.CfnFunction.EnvironmentProperty(
                variables={
                    "CLAIMS_BUCKET": claims_bucket,
                    "CLAIMS_TABLE": claims_table,
                    "ENVIRONMENT": "dev",
                    "LOG_LEVEL": "INFO",
                }
            ),
        )

        # ----------------------------------------------
        # 2. HTTP API Gateway
        # ----------------------------------------------

        self.api = apigateway.CfnApi(
            self,
            "ClaimsHttpApi",
            name="insurance-claims-api",
            description="Insurance claims automation API",
            protocol_type="HTTP",
        )

        # ----------------------------------------------
        # 3. Lambda integration
        # ----------------------------------------------

        self.integration = apigateway.CfnIntegration(
            self,
            "SubmissionIntegration",
            api_id=self.api.ref,
            integration_type="AWS_PROXY",
            integration_method="POST",
            integration_uri=self.submission_function.attr_arn,
            payload_format_version="2.0",
            timeout_in_millis=29000,
        )

        # ----------------------------------------------
        # 4. Authenticated routes
        # ----------------------------------------------

        self.routes = []

        for index, route_key in enumerate(
            API_ROUTES,
            start=1,
        ):
            route = apigateway.CfnRoute(
                self,
                f"ClaimsRoute{index}",
                api_id=self.api.ref,
                route_key=route_key,
                authorization_type="AWS_IAM",
                target=f"integrations/{self.integration.ref}",
            )

            self.routes.append(route)

        # ----------------------------------------------
        # 5. API stage
        # ----------------------------------------------

        self.stage = apigateway.CfnStage(
            self,
            "DefaultStage",
            api_id=self.api.ref,
            stage_name="$default",
            auto_deploy=True,
            default_route_settings=(
                apigateway.CfnStage.RouteSettingsProperty(
                    throttling_burst_limit=5,
                    throttling_rate_limit=2,
                )
            ),
        )

        for route in self.routes:
            self.stage.add_resource_dependency(route)

        # ----------------------------------------------
        # 6. Lambda invocation permission
        # ----------------------------------------------

        self.invocation_permission = lambda_.CfnPermission(
            self,
            "AllowApiGatewayInvocation",
            action="lambda:InvokeFunction",
            function_name=self.submission_function.ref,
            principal="apigateway.amazonaws.com",
            source_arn=(
                f"arn:{self.partition}:execute-api:"
                f"{self.region}:{self.account}:"
                f"{self.api.ref}/*/*/claims*"
            ),
        )

        # ----------------------------------------------
        # 7. Tags
        # ----------------------------------------------

        Tags.of(self).add("Project", "insurance-claims")
        Tags.of(self).add("Environment", "dev")
        Tags.of(self).add("ManagedBy", "CDK")

        # ----------------------------------------------
        # 8. Outputs
        # ----------------------------------------------

        CfnOutput(
            self,
            "SubmissionFunctionName",
            value=self.submission_function.ref,
        )

        CfnOutput(
            self,
            "SubmissionFunctionArn",
            value=self.submission_function.attr_arn,
        )

        CfnOutput(
            self,
            "ClaimsApiId",
            value=self.api.ref,
        )

        CfnOutput(
            self,
            "ClaimsApiUrl",
            value=self.api.attr_api_endpoint,
        )
