import io
from unittest.mock import Mock

import pytest

from src.core.storage import S3Storage
from src.submission.finalization import (
    FinalizationService,
    InvalidUploadError,
    matches_file_signature,
)
from src.submission.schemas import (
    MAX_DOCUMENT_SIZE,
    SubmitClaimRequest,
    UploadedFile,
)

CLAIM_ID = "CLM-TEST-001"


@pytest.fixture
def storage():
    storage = Mock(spec=S3Storage)
    storage.bucket = "test-bucket"
    storage.client = Mock()

    storage.client.head_object.return_value = {
        "ContentLength": 1024,
        "ContentType": "application/pdf",
    }

    storage.client.get_object.return_value = {
        "Body": io.BytesIO(b"%PDF-1.4"),
    }

    return storage


@pytest.fixture
def document():
    return UploadedFile(
        key=f"claims/{CLAIM_ID}/documents/claim.pdf",
        version_id="document-version-1",
    )


def validate_document(storage, document):
    return FinalizationService(storage)._validate_upload(
        upload=document,
        expected_key_base=(f"claims/{CLAIM_ID}/documents/claim"),
        allowed_types={"application/pdf"},
        max_size=MAX_DOCUMENT_SIZE,
    )


@pytest.mark.parametrize(
    ("content_type", "header"),
    [
        ("application/pdf", b"%PDF-1.4"),
        ("image/jpeg", b"\xff\xd8\xff\xe0"),
        ("image/png", b"\x89PNG\r\n\x1a\n"),
        ("image/tiff", b"II*\x00"),
        ("image/tiff", b"MM\x00*"),
    ],
)
def test_valid_signatures(content_type, header):
    assert matches_file_signature(content_type, header)


@pytest.mark.parametrize(
    ("content_type", "header"),
    [
        ("application/pdf", b"plain text"),
        ("image/jpeg", b"not an image"),
        ("image/png", b"GIF89a"),
        ("image/tiff", b"invalid"),
        ("application/zip", b"PK\x03\x04"),
    ],
)
def test_invalid_signatures(content_type, header):
    assert not matches_file_signature(
        content_type,
        header,
    )


def test_valid_document(storage, document):
    reference = validate_document(storage, document)

    assert reference.bucket == storage.bucket
    assert reference.key == document.key
    assert reference.version_id == document.version_id


def test_exact_version_checked(storage, document):
    validate_document(storage, document)

    storage.client.head_object.assert_called_once_with(
        Bucket=storage.bucket,
        Key=document.key,
        VersionId=document.version_id,
    )

    storage.client.get_object.assert_called_once_with(
        Bucket=storage.bucket,
        Key=document.key,
        VersionId=document.version_id,
        Range="bytes=0-15",
    )


def test_other_claim_key_rejected(storage, document):
    document.key = "claims/OTHER/documents/claim.pdf"

    with pytest.raises(InvalidUploadError):
        validate_document(storage, document)

    storage.client.head_object.assert_not_called()


def test_null_version_rejected(storage, document):
    document.version_id = "null"

    with pytest.raises(InvalidUploadError):
        validate_document(storage, document)


@pytest.mark.parametrize(
    "size",
    [0, MAX_DOCUMENT_SIZE + 1],
)
def test_invalid_size(storage, document, size):
    storage.client.head_object.return_value["ContentLength"] = size

    with pytest.raises(InvalidUploadError):
        validate_document(storage, document)


def test_invalid_content_type(storage, document):
    storage.client.head_object.return_value["ContentType"] = "application/zip"

    with pytest.raises(InvalidUploadError):
        validate_document(storage, document)


def test_invalid_binary_content(storage, document):
    storage.client.get_object.return_value = {
        "Body": io.BytesIO(b"fake PDF content"),
    }

    with pytest.raises(InvalidUploadError):
        validate_document(storage, document)


def test_invalid_submission_does_not_publish_manifest(
    storage,
    document,
):
    storage.client.get_object.return_value = {
        "Body": io.BytesIO(b"invalid content"),
    }

    request = SubmitClaimRequest(
        claimant_id="TEST-CLAIMANT",
        document=document,
        images=[
            UploadedFile(
                key=(f"claims/{CLAIM_ID}/images/damage_01.jpg"),
                version_id="image-version-1",
            )
        ],
    )

    with pytest.raises(InvalidUploadError):
        FinalizationService(storage).submit(
            CLAIM_ID,
            request,
        )

    storage.client.put_object.assert_not_called()
