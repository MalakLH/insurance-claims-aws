import io
from urllib.request import Request, urlopen

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from src.contracts.common import S3ObjectReference
from src.core.storage import S3Storage
from src.ingestion.repository import ClaimRepository
from src.submission.schemas import (
    CreateUploadsRequest,
    DocumentUploadRequest,
    ImageUploadRequest,
)
from src.submission.uploads import UploadService

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


def create_pdf() -> bytes:
    buffer = io.BytesIO()

    pdf = canvas.Canvas(buffer)
    pdf.drawString(
        72,
        750,
        "Synthetic insurance claim upload test",
    )
    pdf.save()

    return buffer.getvalue()


def create_image() -> bytes:
    buffer = io.BytesIO()

    image = Image.new(
        "RGB",
        (128, 128),
        color="gray",
    )

    image.save(buffer, format="JPEG")

    return buffer.getvalue()


def test_real_presigned_uploads():
    storage = S3Storage()
    repository = ClaimRepository()
    service = UploadService(storage)

    document_bytes = create_pdf()
    image_bytes = create_image()

    result = service.create_uploads(
        CreateUploadsRequest(
            claimant_id="TEST-CLAIMANT",
            document=DocumentUploadRequest(
                content_type="application/pdf",
                size_bytes=len(document_bytes),
            ),
            images=[
                ImageUploadRequest(
                    content_type="image/jpeg",
                    size_bytes=len(image_bytes),
                )
            ],
        )
    )

    uploaded = []

    try:
        for upload, data in [
            (result.document, document_bytes),
            (result.images[0], image_bytes),
        ]:
            request = Request(
                url=upload.url,
                data=data,
                headers=upload.headers,
                method="PUT",
            )

            with urlopen(
                request,
                timeout=30,
            ) as response:
                version_id = response.headers.get("x-amz-version-id")

                reference = S3ObjectReference(
                    bucket=upload.bucket,
                    key=upload.key,
                    version_id=version_id,
                )

                uploaded.append(reference)

                assert response.status == 200
                assert version_id
                assert version_id != "null"

            assert storage.object_exists(reference)

            assert storage.download_bytes(reference) == data

            print(f"Uploaded and verified: {reference.key}")
            print(f"Version: {reference.version_id}")
            print(f"Size: {len(data)} bytes")

        manifest_reference = S3ObjectReference(
            bucket=storage.bucket,
            key=f"claims/{result.claim_id}/manifest.json",
        )

        assert not storage.object_exists(manifest_reference)

        assert repository.get_claim(result.claim_id) is None

        print(f"\nClaim ID: {result.claim_id}")
        print("Both direct uploads succeeded.")
        print("File contents verified.")
        print("No manifest created.")
        print("No claim registered prematurely.")

    finally:
        for reference in uploaded:
            if reference.version_id:
                storage.client.delete_object(
                    Bucket=reference.bucket,
                    Key=reference.key,
                    VersionId=reference.version_id,
                )
