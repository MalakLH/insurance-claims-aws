import pytest

from src.core.aws import (
    get_aws_client,
    get_aws_session,
)
from src.core.config import get_settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


def test_real_aws_authentication():
    sts = get_aws_client("sts")

    identity = sts.get_caller_identity()

    assert identity["Account"]
    assert identity["Arn"]
    assert identity["UserId"]


def test_real_session_region():
    settings = get_settings()
    session = get_aws_session()

    assert session.region_name == settings.aws_default_region


def test_real_s3_bucket_access():
    settings = get_settings()

    assert settings.claims_bucket, "CLAIMS_BUCKET is not configured"

    s3 = get_aws_client("s3")

    response = s3.head_bucket(
        Bucket=settings.claims_bucket,
    )

    assert response["ResponseMetadata"]["HTTPStatusCode"] == 200


def test_real_s3_bucket_encryption():
    settings = get_settings()

    assert settings.claims_bucket

    s3 = get_aws_client("s3")

    response = s3.get_bucket_encryption(
        Bucket=settings.claims_bucket,
    )

    rules = response["ServerSideEncryptionConfiguration"]["Rules"]

    assert any(
        rule["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"] == "AES256"
        for rule in rules
    )


def test_real_s3_public_access_block():
    settings = get_settings()

    assert settings.claims_bucket

    s3 = get_aws_client("s3")

    response = s3.get_public_access_block(
        Bucket=settings.claims_bucket,
    )

    config = response["PublicAccessBlockConfiguration"]

    assert config["BlockPublicAcls"]
    assert config["IgnorePublicAcls"]
    assert config["BlockPublicPolicy"]
    assert config["RestrictPublicBuckets"]


def test_real_dynamodb_table_access():
    settings = get_settings()

    assert settings.claims_table, "CLAIMS_TABLE is not configured"

    dynamodb = get_aws_client("dynamodb")

    response = dynamodb.describe_table(
        TableName=settings.claims_table,
    )

    table = response["Table"]

    assert table["TableStatus"] == "ACTIVE"

    assert table["BillingModeSummary"]["BillingMode"] == ("PAY_PER_REQUEST")

    assert {
        "AttributeName": "claim_id",
        "KeyType": "HASH",
    } in table["KeySchema"]


def test_textract_client_initialization():
    textract = get_aws_client("textract")

    operations = textract.meta.service_model.operation_names

    assert "StartDocumentAnalysis" in operations
    assert "GetDocumentAnalysis" in operations
