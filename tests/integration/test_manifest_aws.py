from uuid import uuid4

import pytest

from src.contracts.claim import ClaimManifest
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.ingestion.events import ManifestUploadEvent
from src.ingestion.manifest import (
    InvalidManifestError,
    load_manifest,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

@pytest.fixture(scope="module", autouse=True)
def require_manual_ingestion_mode():
    settings = get_settings()

    configuration = get_aws_client(
        "s3"
    ).get_bucket_notification_configuration(
        Bucket=settings.claims_bucket,
    )

    if "EventBridgeConfiguration" in configuration:
        pytest.skip(
            "Requires automatic S3 EventBridge delivery "
            "to be disabled."
        )
        
@pytest.fixture
def storage():
    return S3Storage()


def delete_version(storage, reference):
    storage.client.delete_object(
        Bucket=reference.bucket,
        Key=reference.key,
        VersionId=reference.version_id,
    )


@pytest.fixture
def upload(storage):
    references = []

    def _upload(data, key, content_type):
        reference = storage.upload_bytes(
            data=data,
            key=key,
            content_type=content_type,
        )

        references.append(reference)

        assert reference.version_id
        assert reference.version_id != "null"

        return reference

    yield _upload

    for reference in reversed(references):
        if reference.version_id:
            delete_version(storage, reference)


@pytest.fixture
def manifest(upload):
    claim_id = f"MANIFEST-TEST-{uuid4().hex}"
    prefix = f"claims/{claim_id}"

    document = upload(
        b"Test document content",
        f"{prefix}/documents/claim.pdf",
        "application/pdf",
    )

    image = upload(
        b"Test image content",
        f"{prefix}/images/damage.jpg",
        "image/jpeg",
    )

    return ClaimManifest(
        claim_id=claim_id,
        claimant_id="TEST-CUSTOMER",
        document=document,
        images=[image],
    )


def publish_manifest(upload, manifest):
    reference = upload(
        manifest.model_dump_json().encode("utf-8"),
        f"claims/{manifest.claim_id}/manifest.json",
        "application/json",
    )

    return ManifestUploadEvent(
        claim_id=manifest.claim_id,
        manifest_reference=reference,
    )


def test_real_valid_manifest(storage, upload, manifest):
    event = publish_manifest(upload, manifest)

    loaded = load_manifest(event, storage)

    assert loaded == manifest

    print("\nManifest successfully loaded from S3")
    print("Claim ID:", loaded.claim_id)
    print("Document:", loaded.document.uri)
    print("Images:", len(loaded.images))


def test_real_missing_document(storage, upload, manifest):
    delete_version(storage, manifest.document)

    event = publish_manifest(upload, manifest)

    with pytest.raises(
        InvalidManifestError,
        match="Referenced file does not exist",
    ):
        load_manifest(event, storage)

    print("\nMissing document correctly rejected")


def test_real_missing_image(storage, upload, manifest):
    delete_version(storage, manifest.images[0])

    event = publish_manifest(upload, manifest)

    with pytest.raises(
        InvalidManifestError,
        match="Referenced file does not exist",
    ):
        load_manifest(event, storage)

    print("\nMissing image correctly rejected")


def test_real_invalid_json(storage, upload, manifest):
    reference = upload(
        b"{invalid json",
        f"claims/{manifest.claim_id}/manifest.json",
        "application/json",
    )

    event = ManifestUploadEvent(
        claim_id=manifest.claim_id,
        manifest_reference=reference,
    )

    with pytest.raises(
        InvalidManifestError,
        match="invalid JSON",
    ):
        load_manifest(event, storage)

    print("\nInvalid JSON correctly rejected")


def test_real_manifest_versioning(storage, upload, manifest):
    first_event = publish_manifest(upload, manifest)

    updated_manifest = manifest.model_copy(update={"claimant_id": "UPDATED-CUSTOMER"})

    second_event = publish_manifest(
        upload,
        updated_manifest,
    )

    assert (
        first_event.manifest_reference.version_id
        != second_event.manifest_reference.version_id
    )

    first_loaded = load_manifest(first_event, storage)
    second_loaded = load_manifest(second_event, storage)

    assert first_loaded == manifest
    assert second_loaded == updated_manifest

    print("\nExact manifest versions correctly retrieved")


def test_real_missing_document_version(
    storage,
    upload,
    manifest,
):
    old_document = manifest.document

    new_document = upload(
        b"Updated document content",
        old_document.key,
        "application/pdf",
    )

    assert new_document.version_id != old_document.version_id

    delete_version(storage, old_document)

    assert storage.object_exists(new_document)
    assert not storage.object_exists(old_document)

    event = publish_manifest(upload, manifest)

    with pytest.raises(
        InvalidManifestError,
        match="Referenced file does not exist",
    ):
        load_manifest(event, storage)

    print("\nUnavailable document version correctly rejected")
