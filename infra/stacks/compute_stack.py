from aws_cdk import CfnOutput, Stack, Tags
from aws_cdk import aws_lambda as lambda_
from constructs import Construct


class ComputeStack(Stack):
    """Compute infrastructure for insurance claim processing."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        claims_bucket: str,
        claims_table: str,
        document_code_key: str,
        document_code_version: str,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.document_processor = lambda_.CfnFunction(
            self,
            "DocumentProcessor",
            function_name="insurance-claims-document-processor",
            description="Asynchronous Textract document processing",
            runtime="python3.13",
            handler="src.documents.handler.lambda_handler",
            role=lab_role_arn,
            architectures=["x86_64"],
            memory_size=512,
            timeout=180,
            code=lambda_.CfnFunction.CodeProperty(
                s3_bucket=claims_bucket,
                s3_key=document_code_key,
                s3_object_version=document_code_version,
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

        Tags.of(self).add("Project", "insurance-claims")
        Tags.of(self).add("Environment", "dev")
        Tags.of(self).add("ManagedBy", "CDK")

        CfnOutput(
            self,
            "DocumentProcessorName",
            value=self.document_processor.ref,
        )

        CfnOutput(
            self,
            "DocumentProcessorArn",
            value=self.document_processor.attr_arn,
        )
