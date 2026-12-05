import io
import json
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError

from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage


@pytest.fixture
def storage():
    with patch("src.core.storage.get_aws_client") as factory:
        service = S3Storage(bucket="test-claims-bucket")
        yield service, factory.return_value


def test_missing_bucket():
    with pytest.raises(ValueError, match="not configured"):
        S3Storage(bucket="")


def test_upload_bytes(storage):
    service, client = storage

    client.put_object.return_value = {
        "VersionId": "version-1",
    }

    reference = service.upload_bytes(
        b"test document",
        "claims/test/document.pdf",
        "application/pdf",
    )

    client.put_object.assert_called_once_with(
        Bucket="test-claims-bucket",
        Key="claims/test/document.pdf",
        Body=b"test document",
        ContentType="application/pdf",
    )

    assert reference.bucket == "test-claims-bucket"
    assert reference.key == "claims/test/document.pdf"
    assert reference.version_id == "version-1"


def test_upload_without_version(storage):
    service, client = storage
    client.put_object.return_value = {}

    reference = service.upload_bytes(
        b"content",
        "test.txt",
    )

    assert reference.version_id is None


def test_upload_file(storage, tmp_path):
    service, client = storage

    path = tmp_path / "claim.pdf"
    path.write_bytes(b"%PDF-test")

    client.put_object.return_value = {
        "VersionId": "version-2",
    }

    reference = service.upload_file(
        path,
        "claims/test/claim.pdf",
    )

    assert reference.version_id == "version-2"

    arguments = client.put_object.call_args.kwargs

    assert arguments["ContentType"] == "application/pdf"
    assert arguments["Key"] == "claims/test/claim.pdf"


def test_upload_missing_file(storage, tmp_path):
    service, client = storage

    with pytest.raises(FileNotFoundError):
        service.upload_file(
            tmp_path / "missing.pdf",
            "claims/test/claim.pdf",
        )

    client.put_object.assert_not_called()


def test_upload_json(storage):
    service, client = storage

    client.put_object.return_value = {}

    payload = {
        "claim_id": "CLM-001",
        "status": "SUBMITTED",
    }

    service.upload_json(
        payload,
        "claims/CLM-001/manifest.json",
    )

    arguments = client.put_object.call_args.kwargs

    assert arguments["ContentType"] == "application/json"
    assert json.loads(arguments["Body"]) == payload


def test_json_rejects_nonfinite_values(storage):
    service, client = storage

    with pytest.raises(ValueError):
        service.upload_json(
            {"score": float("nan")},
            "results/test.json",
        )

    client.put_object.assert_not_called()


@pytest.mark.parametrize(
    "key",
    [
        "",
        " ",
        "/claims/test.pdf",
        "claims\\test.pdf",
        "claims/../test.pdf",
        "claims/./test.pdf",
        "a" * 1025,
    ],
)
def test_invalid_keys(storage, key):
    service, client = storage

    with pytest.raises(ValueError):
        service.upload_bytes(b"test", key)

    client.put_object.assert_not_called()


def test_download_bytes(storage):
    service, client = storage

    body = io.BytesIO(b"document content")

    client.get_object.return_value = {
        "Body": body,
    }

    reference = S3ObjectReference(
        bucket="test-claims-bucket",
        key="claims/test.pdf",
        version_id="version-1",
    )

    result = service.download_bytes(reference)

    assert result == b"document content"
    assert body.closed

    client.get_object.assert_called_once_with(
        Bucket="test-claims-bucket",
        Key="claims/test.pdf",
        VersionId="version-1",
    )


def test_download_json(storage):
    service, client = storage

    client.get_object.return_value = {
        "Body": io.BytesIO(b'{"claim_id": "CLM-001"}'),
    }

    reference = S3ObjectReference(
        bucket="test-claims-bucket",
        key="manifest.json",
    )

    assert service.download_json(reference) == {
        "claim_id": "CLM-001",
    }


def test_object_exists(storage):
    service, client = storage

    reference = S3ObjectReference(
        bucket="test-claims-bucket",
        key="claim.pdf",
    )

    assert service.object_exists(reference) is True

    client.head_object.assert_called_once_with(
        Bucket="test-claims-bucket",
        Key="claim.pdf",
    )


@pytest.mark.parametrize(
    "code",
    ["404", "NoSuchKey", "NoSuchVersion", "NotFound"],
)
def test_missing_object(storage, code):
    service, client = storage

    client.head_object.side_effect = ClientError(
        {"Error": {"Code": code}},
        "HeadObject",
    )

    reference = S3ObjectReference(
        bucket="test-claims-bucket",
        key="missing.pdf",
    )

    assert service.object_exists(reference) is False


def test_access_denied_is_not_missing(storage):
    service, client = storage

    client.head_object.side_effect = ClientError(
        {"Error": {"Code": "403"}},
        "HeadObject",
    )

    reference = S3ObjectReference(
        bucket="test-claims-bucket",
        key="private.pdf",
    )

    with pytest.raises(ClientError):
        service.object_exists(reference)
