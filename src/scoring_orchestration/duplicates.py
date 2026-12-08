
import hashlib

from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage


def detect_duplicate_images(
    images: list[S3ObjectReference],
    storage: S3Storage,
) -> bool:
    """Detect byte-identical images within a single claim."""

    if not images:
        raise ValueError("At least one image is required")

    seen_hashes: set[str] = set()
    duplicate_detected = False

    for image in images:
        if not image.version_id or image.version_id.strip() in {
            "",
            "null",
        }:
            raise ValueError("Image version ID is required")

        content = storage.download_bytes(image)

        if not content:
            raise ValueError("Image content is empty")

        digest = hashlib.sha256(content).hexdigest()

        if digest in seen_hashes:
            duplicate_detected = True

        seen_hashes.add(digest)

    return duplicate_detected
