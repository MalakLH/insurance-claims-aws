from uuid import uuid4

import pytest

from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


@pytest.fixture
def storage():
    service = S3Storage()
    references = []

    yield service, references

    for reference in reversed(references):
        parameters = {
            "Bucket": reference.bucket,
            "Key": reference.key,
        }

        if reference.version_id:
            parameters["VersionId"] = reference.version_id

        service.client.delete_object(**parameters)


def test_real_binary_roundtrip(storage):
    service, references = storage

    key = f"smoke/storage/{uuid4()}/document.bin"
    payload = b"Insurance claims storage integration test"

    reference = service.upload_bytes(payload, key)
    references.append(reference)

    assert service.object_exists(reference)
    assert service.download_bytes(reference) == payload
    assert reference.version_id is not None


def test_real_json_roundtrip(storage):
    service, references = storage

    key = f"smoke/storage/{uuid4()}/result.json"

    payload = {
        "claim_id": "TEST-001",
        "confidence": 0.95,
        "status": "SUCCESS",
    }

    reference = service.upload_json(payload, key)
    references.append(reference)

    assert service.object_exists(reference)
    assert service.download_json(reference) == payload


def test_real_file_upload(storage, tmp_path):
    service, references = storage

    path = tmp_path / "document.txt"
    path.write_text("Synthetic test", encoding="utf-8")

    reference = service.upload_file(
        path,
        f"smoke/storage/{uuid4()}/document.txt",
    )

    references.append(reference)

    assert service.download_bytes(reference) == path.read_bytes()


def test_real_object_versioning(storage):
    service, references = storage

    key = f"smoke/storage/{uuid4()}/versioned.txt"

    first = service.upload_bytes(b"first version", key)
    references.append(first)

    second = service.upload_bytes(b"second version", key)
    references.append(second)

    assert first.version_id
    assert second.version_id
    assert first.version_id != second.version_id

    assert service.download_bytes(first) == b"first version"
    assert service.download_bytes(second) == b"second version"


def test_real_missing_object(storage):
    service, _ = storage

    reference = S3ObjectReference(
        bucket=service.bucket,
        key=f"smoke/storage/{uuid4()}/missing.txt",
    )

    assert service.object_exists(reference) is False


def test_real_object_metadata(storage):
    service, references = storage

    reference = service.upload_json(
        {"test": True},
        f"smoke/storage/{uuid4()}/metadata.json",
    )

    references.append(reference)

    metadata = service.client.head_object(
        Bucket=reference.bucket,
        Key=reference.key,
        VersionId=reference.version_id,
    )

    assert metadata["ContentType"] == "application/json"
    assert metadata["ServerSideEncryption"] == "AES256"
