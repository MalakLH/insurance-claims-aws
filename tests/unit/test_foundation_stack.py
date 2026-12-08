import pytest
from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)
from aws_cdk.assertions import Match, Template

from infra.stacks.foundation_stack import FoundationStack


@pytest.fixture(scope="module")
def template():
    app = App()

    stack = FoundationStack(
        app,
        "TestFoundation",
        lab_role_arn=("arn:aws:iam::123456789012:role/LabRole"),
        env=Environment(
            account="123456789012",
            region="us-east-1",
        ),
        synthesizer=BootstraplessSynthesizer(),
    )

    return Template.from_stack(stack)


def test_one_s3_bucket(template):
    template.resource_count_is(
        "AWS::S3::Bucket",
        1,
    )


def test_one_dynamodb_table(template):
    template.resource_count_is(
        "AWS::DynamoDB::Table",
        1,
    )


def test_no_new_iam_roles(template):
    template.resource_count_is(
        "AWS::IAM::Role",
        0,
    )


def test_no_new_iam_policies(template):
    template.resource_count_is(
        "AWS::IAM::Policy",
        0,
    )


def test_no_custom_resources(template):
    template.resource_count_is(
        "AWS::CloudFormation::CustomResource",
        0,
    )

    assert not any(
        resource["Type"].startswith("Custom::")
        for resource in template.to_json().get("Resources", {}).values()
    )


def test_bucket_encryption(template):
    template.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "BucketEncryption": {
                "ServerSideEncryptionConfiguration": [
                    {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}
                ]
            }
        },
    )


def test_bucket_public_access_blocked(template):
    template.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            }
        },
    )


def test_bucket_versioning(template):
    template.has_resource_properties(
        "AWS::S3::Bucket",
        {"VersioningConfiguration": {"Status": "Enabled"}},
    )


def test_bucket_enforces_https(template):
    template.has_resource_properties(
        "AWS::S3::BucketPolicy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Effect": "Deny",
                                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
                            }
                        )
                    ]
                )
            }
        },
    )


def test_bucket_retention(template):
    template.has_resource(
        "AWS::S3::Bucket",
        {
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
        },
    )


def test_dynamodb_on_demand(template):
    template.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "BillingMode": "PAY_PER_REQUEST",
        },
    )


def test_dynamodb_partition_key(template):
    template.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "KeySchema": [
                {
                    "AttributeName": "claim_id",
                    "KeyType": "HASH",
                }
            ],
            "AttributeDefinitions": [
                {
                    "AttributeName": "claim_id",
                    "AttributeType": "S",
                }
            ],
        },
    )


def test_dynamodb_retention(template):
    template.has_resource(
        "AWS::DynamoDB::Table",
        {
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
        },
    )


@pytest.mark.parametrize(
    "output_name",
    [
        "ClaimsBucketName",
        "ClaimsBucketArn",
        "ClaimsTableName",
        "ClaimsTableArn",
        "LabRoleArn",
    ],
)
def test_stack_outputs(template, output_name):
    template.has_output(
        output_name,
        {},
    )
