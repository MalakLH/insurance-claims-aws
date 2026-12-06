from typing import Any

from pydantic import ValidationError

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage
from src.ingestion.events import ManifestUploadEvent


class InvalidManifestError(ValueError):
    """The submitted claim manifest is invalid."""


def validate_file_reference(
    reference: S3ObjectReference,
    expected_bucket: str,
    expected_prefix: str,
) -> None:
    """Validate the location and version of a claim file."""

    if reference.bucket != expected_bucket:
        raise InvalidManifestError("File belongs to an unexpected bucket")

    if not reference.key.startswith(expected_prefix):
        raise InvalidManifestError(
            f"File is outside the expected prefix: {expected_prefix}"
        )

    relative_key = reference.key[len(expected_prefix) :]

    if (
        not relative_key
        or "\\" in reference.key
        or any(part in {"", ".", ".."} for part in reference.key.split("/"))
        or len(reference.key.encode("utf-8")) > 1024
    ):
        raise InvalidManifestError("Invalid file key")

    if not reference.version_id or reference.version_id == "null":
        raise InvalidManifestError("File version is required")


def validate_manifest(
    payload: Any,
    event: ManifestUploadEvent,
) -> ClaimManifest:
    """Validate manifest contents without making AWS calls."""

    if not isinstance(payload, dict):
        raise InvalidManifestError("Manifest must be a JSON object")

    required_fields = {
        "schema_version",
        "claim_id",
        "submitted_at",
    }

    missing_fields = required_fields - payload.keys()

    if missing_fields:
        raise InvalidManifestError(f"Missing manifest fields: {sorted(missing_fields)}")

    try:
        manifest = ClaimManifest.model_validate(payload)

    except ValidationError as exc:
        raise InvalidManifestError(
            "Manifest does not match the claim contract"
        ) from exc

    if manifest.schema_version != "1.0":
        raise InvalidManifestError("Unsupported manifest schema version")

    if manifest.claim_id != event.claim_id:
        raise InvalidManifestError("Manifest claim ID does not match the event")

    if manifest.submitted_at.utcoffset() is None:
        raise InvalidManifestError("Submission timestamp must include a timezone")

    bucket = event.manifest_reference.bucket
    prefix = f"claims/{manifest.claim_id}"

    validate_file_reference(
        manifest.document,
        expected_bucket=bucket,
        expected_prefix=f"{prefix}/documents/",
    )

    for image in manifest.images:
        validate_file_reference(
            image,
            expected_bucket=bucket,
            expected_prefix=f"{prefix}/images/",
        )

    return manifest


def load_manifest(
    event: ManifestUploadEvent,
    storage: S3Storage | None = None,
) -> ClaimManifest:
    """Download and validate a versioned manifest and its files."""

    if storage is None:
        storage = S3Storage(bucket=event.manifest_reference.bucket)

    try:
        payload = storage.download_json(event.manifest_reference)

    except ValueError as exc:
        raise InvalidManifestError("Manifest contains invalid JSON") from exc

    manifest = validate_manifest(payload, event)

    references = [
        manifest.document,
        *manifest.images,
    ]

    for reference in references:
        if not storage.object_exists(reference):
            raise InvalidManifestError(
                f"Referenced file does not exist: {reference.uri}"
            )

    return manifest
