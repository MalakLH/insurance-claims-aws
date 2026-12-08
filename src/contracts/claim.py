from datetime import UTC, datetime
from typing import Annotated, Self
from uuid import uuid4

from pydantic import Field, model_validator

from src.contracts.common import (
    ContractModel,
    NonEmptyString,
    S3ObjectReference,
)

ClaimId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
    ),
]


class ClaimManifest(ContractModel):
    schema_version: str = "1.0"

    claim_id: ClaimId = Field(default_factory=lambda: str(uuid4()))

    submitted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    claimant_id: NonEmptyString
    document: S3ObjectReference

    images: list[S3ObjectReference] = Field(
        min_length=1,
        max_length=10,
    )

    @model_validator(mode="after")
    def validate_files(self) -> Self:

        allowed_document_extensions = (
            ".pdf",
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
        )

        if not self.document.key.lower().endswith(allowed_document_extensions):
            raise ValueError("Claim document must be a PDF, JPG, JPEG, PNG or TIFF")

        allowed_extensions = (".jpg", ".jpeg", ".png")
        seen = set()

        for image in self.images:
            if not image.key.lower().endswith(allowed_extensions):
                raise ValueError("Images must be JPG, JPEG or PNG")

            identity = (image.bucket, image.key)

            if identity in seen:
                raise ValueError("Duplicate image reference")

            seen.add(identity)

        return self
