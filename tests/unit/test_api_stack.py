import pytest
from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)
from aws_cdk.assertions import Match, Template

from infra.stacks.api_stack import API_ROUTES, ApiStack


@pytest.fixture
def template():
    app = App()

    stack = ApiStack(
        app,
        "TestApiStack",
        lab_role_arn=("arn:aws:iam::123456789012:role/LabRole"),
        claims_bucket="test-claims-bucket",
        claims_table="test-claims-table",
        submission_code_key="deployment/submission.zip",
        submission_code_version="version-001",
        env=Environment(
            account="123456789012",
            region="us-east-1",
        ),
        synthesizer=BootstraplessSynthesizer(),
    )

    return Template.from_stack(stack)


def test_submission_lambda(template):
    template.resource_count_is(
        "AWS::Lambda::Function",
        1,
    )

    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "insurance-claims-submission",
            "Runtime": "python3.13",
            "Handler": "src.submission.handler.lambda_handler",
            "MemorySize": 512,
            "Timeout": 28,
            "Architectures": ["x86_64"],
            "Role": ("arn:aws:iam::123456789012:role/LabRole"),
        },
    )


def test_versioned_lambda_artifact(template):
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Code": {
                "S3Bucket": "test-claims-bucket",
                "S3Key": "deployment/submission.zip",
                "S3ObjectVersion": "version-001",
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
                    "ENVIRONMENT": "dev",
                    "LOG_LEVEL": "INFO",
                }
            }
        },
    )


def test_http_api(template):
    template.resource_count_is(
        "AWS::ApiGatewayV2::Api",
        1,
    )

    template.has_resource_properties(
        "AWS::ApiGatewayV2::Api",
        {
            "Name": "insurance-claims-api",
            "ProtocolType": "HTTP",
        },
    )


def test_lambda_proxy_integration(template):
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Integration",
        {
            "IntegrationType": "AWS_PROXY",
            "IntegrationMethod": "POST",
            "PayloadFormatVersion": "2.0",
            "TimeoutInMillis": 29000,
        },
    )


def test_route_count(template):
    template.resource_count_is(
        "AWS::ApiGatewayV2::Route",
        7,
    )


@pytest.mark.parametrize("route_key", API_ROUTES)
def test_authenticated_routes(template, route_key):
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Route",
        {
            "RouteKey": route_key,
            "AuthorizationType": "AWS_IAM",
        },
    )


def test_default_stage(template):
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Stage",
        {
            "StageName": "$default",
            "AutoDeploy": True,
            "DefaultRouteSettings": {
                "ThrottlingBurstLimit": 5,
                "ThrottlingRateLimit": 2,
            },
        },
    )


def test_invocation_permission(template):
    template.has_resource_properties(
        "AWS::Lambda::Permission",
        {
            "Action": "lambda:InvokeFunction",
            "Principal": "apigateway.amazonaws.com",
            "SourceArn": Match.any_value(),
        },
    )


def test_no_new_iam_roles(template):
    template.resource_count_is(
        "AWS::IAM::Role",
        0,
    )

    template.resource_count_is(
        "AWS::IAM::Policy",
        0,
    )


def test_no_duplicate_storage(template):
    template.resource_count_is(
        "AWS::S3::Bucket",
        0,
    )

    template.resource_count_is(
        "AWS::DynamoDB::Table",
        0,
    )


def test_api_outputs(template):
    template.has_output(
        "ClaimsApiId",
        {},
    )

    template.has_output(
        "ClaimsApiUrl",
        {},
    )

    template.has_output(
        "SubmissionFunctionName",
        {},
    )
