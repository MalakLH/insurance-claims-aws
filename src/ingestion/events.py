import re
from dataclasses import dataclass
from typing import Any

from src.contracts.common import S3ObjectReference
from src.core.config import get_settings

MANIFEST_KEY_PATTERN = re.compile(
    r"claims/(?P<claim_id>[a-zA-Z0-9_-]{1,64})/manifest\.json"
)


class InvalidIngestionEvent(ValueError):
    """The event is not a valid claim submission event."""


@dataclass(frozen=True)
class ManifestUploadEvent:
    claim_id: str
    manifest_reference: S3ObjectReference


def parse_manifest_event(
    event: dict[str, Any],
    expected_bucket: str | None = None,
) -> ManifestUploadEvent:
    """Extract a versioned manifest reference from an S3 event."""

    bucket_name = (
        expected_bucket if expected_bucket is not None else get_settings().claims_bucket
    )

    if not bucket_name.strip():
        raise ValueError("Claims bucket is not configured")

    if event.get("source") != "aws.s3":
        raise InvalidIngestionEvent("Unsupported event source")

    if event.get("detail-type") != "Object Created":
        raise InvalidIngestionEvent("Unsupported event type")

    try:
        detail = event["detail"]
        bucket = detail["bucket"]["name"]
        key = detail["object"]["key"]
        version_id = detail["object"]["version-id"]

    except (KeyError, TypeError) as exc:
        raise InvalidIngestionEvent("Missing required S3 event information") from exc

    if bucket != bucket_name:
        raise InvalidIngestionEvent("Unexpected S3 bucket")

    if not isinstance(key, str):
        raise InvalidIngestionEvent("Invalid object key")

    match = MANIFEST_KEY_PATTERN.fullmatch(key)

    if match is None:
        raise InvalidIngestionEvent("Object is not a valid claim manifest")

    if (
        not isinstance(version_id, str)
        or not version_id.strip()
        or version_id == "null"
    ):
        raise InvalidIngestionEvent("Manifest object version is required")

    return ManifestUploadEvent(
        claim_id=match.group("claim_id"),
        manifest_reference=S3ObjectReference(
            bucket=bucket,
            key=key,
            version_id=version_id,
        ),
    )
