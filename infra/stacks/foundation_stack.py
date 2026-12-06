from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    Tags,
)
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from constructs import Construct


class FoundationStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        lab_role_arn: str,
        **kwargs,
    ) -> None:
        super().__init__(
            scope,
            construct_id,
            **kwargs,
        )

        self.lab_role = iam.Role.from_role_arn(
            self,
            "ExistingLabRole",
            role_arn=lab_role_arn,
            mutable=False,
        )

        self.claims_bucket = s3.Bucket(
            self,
            "ClaimsBucket",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            versioned=True,
            object_ownership=(s3.ObjectOwnership.BUCKET_OWNER_ENFORCED),
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="AbortIncompleteUploads",
                    abort_incomplete_multipart_upload_after=(Duration.days(7)),
                ),
            ],
        )

        cfn_bucket = self.claims_bucket.node.default_child

        cfn_bucket.add_property_override(
            "NotificationConfiguration.EventBridgeConfiguration.EventBridgeEnabled",
            True,
        )

        self.claims_table = dynamodb.Table(
            self,
            "ClaimsTable",
            partition_key=dynamodb.Attribute(
                name="claim_id",
                type=dynamodb.AttributeType.STRING,
            ),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            encryption=dynamodb.TableEncryption.AWS_MANAGED,
            removal_policy=RemovalPolicy.RETAIN,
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
            "ClaimsBucketName",
            value=self.claims_bucket.bucket_name,
        )

        CfnOutput(
            self,
            "ClaimsBucketArn",
            value=self.claims_bucket.bucket_arn,
        )

        CfnOutput(
            self,
            "ClaimsTableName",
            value=self.claims_table.table_name,
        )

        CfnOutput(
            self,
            "ClaimsTableArn",
            value=self.claims_table.table_arn,
        )

        CfnOutput(
            self,
            "LabRoleArn",
            value=self.lab_role.role_arn,
        )
