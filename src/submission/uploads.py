from uuid import uuid4

from src.core.storage import S3Storage
from src.submission.schemas import (
    CreateUploadsRequest,
    CreateUploadsResponse,
    PresignedUpload,
)

UPLOAD_EXPIRATION_SECONDS = 900

CONTENT_TYPE_EXTENSIONS = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tiff",
}


class UploadService:
    """Prepare direct-to-S3 uploads for new claims."""

    def __init__(
        self,
        storage: S3Storage | None = None,
    ) -> None:
        self.storage = storage if storage is not None else S3Storage()

    def _create_upload(
        self,
        key: str,
        content_type: str,
        size_bytes: int,
    ) -> PresignedUpload:
        url = self.storage.client.generate_presigned_url(
            ClientMethod="put_object",
            Params={
                "Bucket": self.storage.bucket,
                "Key": key,
                "ContentType": content_type,
                "ContentLength": size_bytes,
            },
            ExpiresIn=UPLOAD_EXPIRATION_SECONDS,
            HttpMethod="PUT",
        )

        return PresignedUpload(
            bucket=self.storage.bucket,
            key=key,
            url=url,
            headers={
                "Content-Type": content_type,
                "Content-Length": str(size_bytes),
            },
            size_bytes=size_bytes,
            expires_in=UPLOAD_EXPIRATION_SECONDS,
        )

    def create_uploads(
        self,
        request: CreateUploadsRequest,
    ) -> CreateUploadsResponse:
        claim_id = f"CLM-{uuid4().hex}"
        prefix = f"claims/{claim_id}"

        document_extension = CONTENT_TYPE_EXTENSIONS[request.document.content_type]

        document = self._create_upload(
            key=(f"{prefix}/documents/claim{document_extension}"),
            content_type=request.document.content_type,
            size_bytes=request.document.size_bytes,
        )

        images = []

        for index, image in enumerate(
            request.images,
            start=1,
        ):
            extension = CONTENT_TYPE_EXTENSIONS[image.content_type]

            images.append(
                self._create_upload(
                    key=(f"{prefix}/images/damage_{index:02d}{extension}"),
                    content_type=image.content_type,
                    size_bytes=image.size_bytes,
                )
            )

        return CreateUploadsResponse(
            claim_id=claim_id,
            claimant_id=request.claimant_id,
            document=document,
            images=images,
        )
