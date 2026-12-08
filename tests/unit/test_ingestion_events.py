import pytest

from src.ingestion.events import (
    InvalidIngestionEvent,
    parse_manifest_event,
)

BUCKET = "test-claims-bucket"


@pytest.fixture
def event():
    return {
        "source": "aws.s3",
        "detail-type": "Object Created",
        "detail": {
            "bucket": {
                "name": BUCKET,
            },
            "object": {
                "key": "claims/CLM-00001/manifest.json",
                "version-id": "version-123",
            },
        },
    }


def test_valid_manifest_event(event):
    result = parse_manifest_event(event, BUCKET)

    assert result.claim_id == "CLM-00001"
    assert result.manifest_reference.bucket == BUCKET
    assert result.manifest_reference.key == ("claims/CLM-00001/manifest.json")
    assert result.manifest_reference.version_id == "version-123"


def test_invalid_source(event):
    event["source"] = "aws.ec2"

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_invalid_event_type(event):
    event["detail-type"] = "Object Deleted"

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_wrong_bucket(event):
    event["detail"]["bucket"]["name"] = "another-bucket"

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


@pytest.mark.parametrize(
    "key",
    [
        "claims/CLM-001/documents/claim.pdf",
        "claims/CLM-001/images/damage.jpg",
        "claims/CLM-001/results/result.json",
        "deployment/lambda/package.zip",
        "manifest.json",
        "claims//manifest.json",
        "claims/../manifest.json",
        "claims/invalid claim/manifest.json",
        "claims/CLM-001/manifest.json.bak",
        "claims/CLM-001/nested/manifest.json",
        f"claims/{'a' * 65}/manifest.json",
        "",
        None,
    ],
)
def test_invalid_manifest_key(event, key):
    event["detail"]["object"]["key"] = key

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


@pytest.mark.parametrize(
    "version_id",
    ["", " ", "null", None, 123],
)
def test_invalid_version_id(event, version_id):
    event["detail"]["object"]["version-id"] = version_id

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_missing_version_id(event):
    del event["detail"]["object"]["version-id"]

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_missing_detail(event):
    del event["detail"]

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_missing_object(event):
    del event["detail"]["object"]

    with pytest.raises(InvalidIngestionEvent):
        parse_manifest_event(event, BUCKET)


def test_unconfigured_bucket(event):
    with pytest.raises(ValueError, match="not configured"):
        parse_manifest_event(event, "")
