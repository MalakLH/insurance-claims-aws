import json

from botocore.exceptions import ClientError
from pydantic import TypeAdapter

from src.contracts.claim import ClaimId, ClaimManifest
from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage
from src.submission.schemas import (
    MAX_DOCUMENT_SIZE,
    MAX_IMAGE_SIZE,
    SubmitClaimRequest,
    SubmitClaimResponse,
    UploadedFile,
)
from src.submission.uploads import CONTENT_TYPE_EXTENSIONS

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)


class InvalidUploadError(ValueError):
    """An uploaded file does not satisfy submission requirements."""


class SubmissionConflictError(RuntimeError):
    """A different submission already exists for this claim."""


def matches_file_signature(
    content_type: str,
    header: bytes,
) -> bool:
    if content_type == "application/pdf":
        return header.startswith(b"%PDF-")

    if content_type == "image/jpeg":
        return header.startswith(b"\xff\xd8\xff")

    if content_type == "image/png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")

    if content_type == "image/tiff":
        return header.startswith((b"II*\x00", b"MM\x00*"))

    return False


class FinalizationService:
    """Validate uploaded files and publish a claim manifest."""

    def __init__(
        self,
        storage: S3Storage | None = None,
    ) -> None:
        self.storage = storage if storage is not None else S3Storage()

    def _validate_upload(
        self,
        upload: UploadedFile,
        expected_key_base: str,
        allowed_types: set[str],
        max_size: int,
    ) -> S3ObjectReference:
        allowed_keys = {
            expected_key_base + CONTENT_TYPE_EXTENSIONS[content_type]
            for content_type in allowed_types
        }

        if upload.key not in allowed_keys:
            raise InvalidUploadError("Unexpected uploaded file key")

        if upload.version_id == "null":
            raise InvalidUploadError("A versioned S3 object is required")

        parameters = {
            "Bucket": self.storage.bucket,
            "Key": upload.key,
            "VersionId": upload.version_id,
        }

        try:
            metadata = self.storage.client.head_object(**parameters)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {
                "404",
                "NotFound",
                "NoSuchKey",
                "NoSuchVersion",
            }:
                raise InvalidUploadError("Uploaded file does not exist") from exc

            raise

        size = metadata["ContentLength"]
        content_type = metadata.get("ContentType", "")

        if not 0 < size <= max_size:
            raise InvalidUploadError("Uploaded file size is invalid")

        if content_type not in allowed_types:
            raise InvalidUploadError("Unsupported uploaded content type")

        expected_key = expected_key_base + CONTENT_TYPE_EXTENSIONS[content_type]

        if upload.key != expected_key:
            raise InvalidUploadError("File extension and content type do not match")

        response = self.storage.client.get_object(
            **parameters,
            Range="bytes=0-15",
        )

        body = response["Body"]

        try:
            header = body.read()
        finally:
            body.close()

        if not matches_file_signature(content_type, header):
            raise InvalidUploadError("Uploaded file signature is invalid")

        return S3ObjectReference(
            bucket=self.storage.bucket,
            key=upload.key,
            version_id=upload.version_id,
        )

    def _publish_manifest(
        self,
        manifest: ClaimManifest,
    ) -> SubmitClaimResponse:
        key = f"claims/{manifest.claim_id}/manifest.json"

        payload = json.dumps(
            manifest.model_dump(mode="json"),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8")

        already_submitted = False

        try:
            response = self.storage.client.put_object(
                Bucket=self.storage.bucket,
                Key=key,
                Body=payload,
                ContentType="application/json",
                IfNoneMatch="*",
            )

            version_id = response.get("VersionId")

        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {
                "412",
                "PreconditionFailed",
            }:
                raise

            response = self.storage.client.get_object(
                Bucket=self.storage.bucket,
                Key=key,
            )

            body = response["Body"]

            try:
                existing = ClaimManifest.model_validate_json(body.read())
            finally:
                body.close()

            existing_data = existing.model_dump(exclude={"submitted_at"})
            requested_data = manifest.model_dump(exclude={"submitted_at"})

            if existing_data != requested_data:
                raise SubmissionConflictError(
                    "A different manifest already exists"
                ) from exc

            version_id = response.get("VersionId")
            already_submitted = True

        if not version_id or version_id == "null":
            raise RuntimeError("Manifest storage did not return a version ID")

        return SubmitClaimResponse(
            claim_id=manifest.claim_id,
            manifest_key=key,
            manifest_version_id=version_id,
            already_submitted=already_submitted,
        )

    def submit(
        self,
        claim_id: str,
        request: SubmitClaimRequest,
    ) -> SubmitClaimResponse:
        claim_id = CLAIM_ID_ADAPTER.validate_python(claim_id)
        prefix = f"claims/{claim_id}"

        document = self._validate_upload(
            upload=request.document,
            expected_key_base=f"{prefix}/documents/claim",
            allowed_types={
                "application/pdf",
                "image/jpeg",
                "image/png",
                "image/tiff",
            },
            max_size=MAX_DOCUMENT_SIZE,
        )

        images = []

        for index, upload in enumerate(
            request.images,
            start=1,
        ):
            reference = self._validate_upload(
                upload=upload,
                expected_key_base=(f"{prefix}/images/damage_{index:02d}"),
                allowed_types={
                    "image/jpeg",
                    "image/png",
                },
                max_size=MAX_IMAGE_SIZE,
            )

            images.append(reference)

        manifest = ClaimManifest(
            claim_id=claim_id,
            claimant_id=request.claimant_id,
            document=document,
            images=images,
        )

        return self._publish_manifest(manifest)
