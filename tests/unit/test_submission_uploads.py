from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.core.storage import S3Storage
from src.submission.schemas import (
    MAX_DOCUMENT_SIZE,
    MAX_IMAGE_SIZE,
    CreateUploadsRequest,
    DocumentUploadRequest,
    ImageUploadRequest,
)
from src.submission.uploads import (
    UPLOAD_EXPIRATION_SECONDS,
    UploadService,
)


@pytest.fixture
def request_data():
    return CreateUploadsRequest(
        claimant_id="CLAIMANT-001",
        document=DocumentUploadRequest(
            content_type="application/pdf",
            size_bytes=1024,
        ),
        images=[
            ImageUploadRequest(
                content_type="image/jpeg",
                size_bytes=2048,
            ),
            ImageUploadRequest(
                content_type="image/png",
                size_bytes=4096,
            ),
        ],
    )


@pytest.fixture
def storage():
    storage = Mock(spec=S3Storage)
    storage.bucket = "test-claims-bucket"
    storage.client = Mock()

    storage.client.generate_presigned_url.return_value = (
        "https://example.com/signed-upload"
    )

    return storage


def test_create_uploads(storage, request_data):
    result = UploadService(storage).create_uploads(request_data)

    assert result.claim_id.startswith("CLM-")
    assert result.claimant_id == "CLAIMANT-001"
    assert len(result.images) == 2

    assert storage.client.generate_presigned_url.call_count == 3


def test_document_key(storage, request_data):
    result = UploadService(storage).create_uploads(request_data)

    assert result.document.key == (f"claims/{result.claim_id}/documents/claim.pdf")


def test_image_keys(storage, request_data):
    result = UploadService(storage).create_uploads(request_data)

    prefix = f"claims/{result.claim_id}/images"

    assert result.images[0].key == (f"{prefix}/damage_01.jpg")
    assert result.images[1].key == (f"{prefix}/damage_02.png")


def test_signed_parameters(storage, request_data):
    result = UploadService(storage).create_uploads(request_data)

    first_call = storage.client.generate_presigned_url.call_args_list[0]

    assert first_call.kwargs == {
        "ClientMethod": "put_object",
        "Params": {
            "Bucket": storage.bucket,
            "Key": result.document.key,
            "ContentType": "application/pdf",
            "ContentLength": 1024,
        },
        "ExpiresIn": UPLOAD_EXPIRATION_SECONDS,
        "HttpMethod": "PUT",
    }


def test_upload_headers(storage, request_data):
    result = UploadService(storage).create_uploads(request_data)

    assert result.document.headers == {
        "Content-Type": "application/pdf",
        "Content-Length": "1024",
    }

    assert result.document.method == "PUT"
    assert result.document.expires_in == 900


def test_unique_claim_ids(storage, request_data):
    service = UploadService(storage)

    first = service.create_uploads(request_data)
    second = service.create_uploads(request_data)

    assert first.claim_id != second.claim_id


def test_no_manifest_created(storage, request_data):
    UploadService(storage).create_uploads(request_data)

    storage.upload_json.assert_not_called()
    storage.upload_bytes.assert_not_called()
    storage.client.put_object.assert_not_called()


@pytest.mark.parametrize(
    "size",
    [0, -1, MAX_DOCUMENT_SIZE + 1],
)
def test_invalid_document_size(size):
    with pytest.raises(ValidationError):
        DocumentUploadRequest(
            content_type="application/pdf",
            size_bytes=size,
        )


@pytest.mark.parametrize(
    "size",
    [0, -1, MAX_IMAGE_SIZE + 1],
)
def test_invalid_image_size(size):
    with pytest.raises(ValidationError):
        ImageUploadRequest(
            content_type="image/jpeg",
            size_bytes=size,
        )


def test_invalid_document_type():
    with pytest.raises(ValidationError):
        DocumentUploadRequest(
            content_type="application/zip",
            size_bytes=1024,
        )


def test_invalid_image_type():
    with pytest.raises(ValidationError):
        ImageUploadRequest(
            content_type="image/gif",
            size_bytes=1024,
        )


def test_no_images(request_data):
    with pytest.raises(ValidationError):
        CreateUploadsRequest(
            claimant_id=request_data.claimant_id,
            document=request_data.document,
            images=[],
        )


def test_too_many_images(request_data):
    with pytest.raises(ValidationError):
        CreateUploadsRequest(
            claimant_id=request_data.claimant_id,
            document=request_data.document,
            images=[request_data.images[0]] * 11,
        )
