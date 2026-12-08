import pytest

from src.contracts.common import S3ObjectReference
from src.ingestion.events import ManifestUploadEvent
from src.ingestion.manifest import (
    InvalidManifestError,
    validate_manifest,
)

BUCKET = "test-claims-bucket"
CLAIM_ID = "CLM-00001"
PREFIX = f"claims/{CLAIM_ID}"


@pytest.fixture
def event():
    return ManifestUploadEvent(
        claim_id=CLAIM_ID,
        manifest_reference=S3ObjectReference(
            bucket=BUCKET,
            key=f"{PREFIX}/manifest.json",
            version_id="manifest-version",
        ),
    )


@pytest.fixture
def payload():
    return {
        "schema_version": "1.0",
        "claim_id": CLAIM_ID,
        "submitted_at": "2026-12-06T10:00:00+00:00",
        "claimant_id": "CUSTOMER-001",
        "document": {
            "bucket": BUCKET,
            "key": f"{PREFIX}/documents/claim.pdf",
            "version_id": "document-version",
        },
        "images": [
            {
                "bucket": BUCKET,
                "key": f"{PREFIX}/images/damage.jpg",
                "version_id": "image-version",
            }
        ],
    }


def test_valid_manifest(payload, event):
    result = validate_manifest(payload, event)

    assert result.claim_id == CLAIM_ID
    assert result.document.bucket == BUCKET
    assert len(result.images) == 1


@pytest.mark.parametrize("value", [None, [], "invalid", 123])
def test_invalid_payload(value, event):
    with pytest.raises(InvalidManifestError):
        validate_manifest(value, event)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "claim_id",
        "submitted_at",
        "claimant_id",
        "document",
        "images",
    ],
)
def test_missing_required_field(payload, event, field):
    del payload[field]

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_claim_id_mismatch(payload, event):
    payload["claim_id"] = "CLM-99999"

    with pytest.raises(
        InvalidManifestError,
        match="claim ID",
    ):
        validate_manifest(payload, event)


def test_unsupported_schema_version(payload, event):
    payload["schema_version"] = "2.0"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_timestamp_without_timezone(payload, event):
    payload["submitted_at"] = "2026-12-06T10:00:00"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_wrong_document_bucket(payload, event):
    payload["document"]["bucket"] = "another-bucket"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_wrong_image_bucket(payload, event):
    payload["images"][0]["bucket"] = "another-bucket"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


@pytest.mark.parametrize(
    "key",
    [
        "claims/CLM-99999/documents/claim.pdf",
        f"{PREFIX}/images/claim.pdf",
        f"{PREFIX}/documents/../claim.pdf",
        f"{PREFIX}/documents//claim.pdf",
        f"{PREFIX}/documents/invalid.exe",
        "deployment/claim.pdf",
    ],
)
def test_invalid_document_key(payload, event, key):
    payload["document"]["key"] = key

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_image_from_another_claim(payload, event):
    payload["images"][0]["key"] = "claims/CLM-99999/images/damage.jpg"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


@pytest.mark.parametrize(
    "version_id",
    [None, "", " ", "null"],
)
def test_missing_document_version(
    payload,
    event,
    version_id,
):
    payload["document"]["version_id"] = version_id

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_missing_image_version(payload, event):
    del payload["images"][0]["version_id"]

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_empty_images(payload, event):
    payload["images"] = []

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_duplicate_images(payload, event):
    payload["images"].append(payload["images"][0].copy())

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_too_many_images(payload, event):
    payload["images"] = [
        {
            "bucket": BUCKET,
            "key": f"{PREFIX}/images/damage_{i}.jpg",
            "version_id": f"version-{i}",
        }
        for i in range(11)
    ]

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)


def test_unexpected_field(payload, event):
    payload["unexpected_field"] = "unexpected value"

    with pytest.raises(InvalidManifestError):
        validate_manifest(payload, event)
