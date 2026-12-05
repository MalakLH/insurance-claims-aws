import pytest
from aws_cdk import App, BootstraplessSynthesizer
from aws_cdk.assertions import Match, Template

from infra.stacks.compute_stack import ComputeStack

ROLE_ARN = "arn:aws:iam::123456789012:role/LabRole"


@pytest.fixture
def template():
    app = App()

    stack = ComputeStack(
        app,
        "TestCompute",
        lab_role_arn=ROLE_ARN,
        claims_bucket="test-claims-bucket",
        claims_table="test-claims-table",
        document_code_key="deployment/lambda/test.zip",
        document_code_version="test-version",
        synthesizer=BootstraplessSynthesizer(),
    )

    return Template.from_stack(stack)


def test_one_lambda_function(template):
    template.resource_count_is("AWS::Lambda::Function", 1)


def test_no_new_iam_roles(template):
    template.resource_count_is("AWS::IAM::Role", 0)


def test_no_new_iam_policies(template):
    template.resource_count_is("AWS::IAM::Policy", 0)


def test_existing_role_is_used(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {"Role": ROLE_ARN},
    )


def test_lambda_runtime(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Runtime": "python3.13",
            "Architectures": ["x86_64"],
        },
    )


def test_lambda_handler(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Handler": "src.documents.handler.lambda_handler",
        },
    )


def test_lambda_resources(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "MemorySize": 512,
            "Timeout": 180,
        },
    )


def test_versioned_deployment_artifact(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Code": {
                "S3Bucket": "test-claims-bucket",
                "S3Key": "deployment/lambda/test.zip",
                "S3ObjectVersion": "test-version",
            }
        },
    )


def test_environment_variables(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Environment": {
                "Variables": {
                    "CLAIMS_BUCKET": "test-claims-bucket",
                    "CLAIMS_TABLE": "test-claims-table",
                    "ENVIRONMENT": "dev",
                    "LOG_LEVEL": "INFO",
                    "AWS_PROFILE": Match.absent(),
                }
            }
        },
    )


def test_no_new_storage_resources(template):
    template.resource_count_is("AWS::S3::Bucket", 0)

    template.resource_count_is("AWS::DynamoDB::Table", 0)


def test_function_outputs(template):
    template.has_output(
        "DocumentProcessorName",
        {"Value": Match.any_value()},
    )

    template.has_output(
        "DocumentProcessorArn",
        {"Value": Match.any_value()},
    )
