import pytest
from aws_cdk import App, BootstraplessSynthesizer
from aws_cdk.assertions import Template

from infra.stacks.ingestion_stack import IngestionStack

ROLE_ARN = "arn:aws:iam::123456789012:role/LabRole"

STATE_MACHINE_ARN = (
    "arn:aws:states:us-east-1:123456789012:"
    "stateMachine:insurance-claims-document-workflow"
)


@pytest.fixture
def template():
    app = App()

    stack = IngestionStack(
        app,
        "TestIngestionStack",
        lab_role_arn=ROLE_ARN,
        claims_bucket="test-claims-bucket",
        claims_table="test-claims-table",
        state_machine_arn=STATE_MACHINE_ARN,
        ingestion_code_key="deployment/lambda/ingestion/test.zip",
        ingestion_code_version="test-version",
        synthesizer=BootstraplessSynthesizer(),
    )

    return Template.from_stack(stack)


def test_lambda_created(template):
    template.resource_count_is(
        "AWS::Lambda::Function",
        1,
    )


def test_lambda_configuration(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "insurance-claims-ingestion",
            "Runtime": "python3.13",
            "Handler": "src.ingestion.handler.lambda_handler",
            "Role": ROLE_ARN,
            "Architectures": ["x86_64"],
            "MemorySize": 512,
            "Timeout": 60,
        },
    )


def test_versioned_deployment_artifact(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Code": {
                "S3Bucket": "test-claims-bucket",
                "S3Key": "deployment/lambda/ingestion/test.zip",
                "S3ObjectVersion": "test-version",
            }
        },
    )


def test_lambda_environment(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Environment": {
                "Variables": {
                    "CLAIMS_BUCKET": "test-claims-bucket",
                    "CLAIMS_TABLE": "test-claims-table",
                    "CLAIMS_STATE_MACHINE_ARN": STATE_MACHINE_ARN,
                    "ENVIRONMENT": "dev",
                    "LOG_LEVEL": "INFO",
                }
            }
        },
    )


def test_eventbridge_rule_created(template):
    template.resource_count_is(
        "AWS::Events::Rule",
        1,
    )


def test_eventbridge_pattern(template):
    template.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Name": "insurance-claims-manifest-upload",
            "State": "ENABLED",
            "EventPattern": {
                "source": ["aws.s3"],
                "detail-type": ["Object Created"],
                "detail": {
                    "bucket": {
                        "name": ["test-claims-bucket"],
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
        },
    )


def test_eventbridge_target(template):
    template.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Targets": [
                {
                    "Id": "IngestionLambda",
                    "Arn": {
                        "Fn::GetAtt": [
                            "IngestionFunction",
                            "Arn",
                        ]
                    },
                    "RetryPolicy": {
                        "MaximumEventAgeInSeconds": 3600,
                        "MaximumRetryAttempts": 3,
                    },
                }
            ]
        },
    )


def test_invocation_permission(template):
    template.has_resource_properties(
        "AWS::Lambda::Permission",
        {
            "Action": "lambda:InvokeFunction",
            "Principal": "events.amazonaws.com",
            "FunctionName": {
                "Ref": "IngestionFunction",
            },
            "SourceArn": {
                "Fn::GetAtt": [
                    "ManifestUploadRule",
                    "Arn",
                ]
            },
        },
    )


def test_no_new_iam_roles(template):
    template.resource_count_is(
        "AWS::IAM::Role",
        0,
    )


def test_no_new_storage_resources(template):
    template.resource_count_is(
        "AWS::S3::Bucket",
        0,
    )

    template.resource_count_is(
        "AWS::DynamoDB::Table",
        0,
    )
