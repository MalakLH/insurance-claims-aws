from typing import Literal

from pydantic import Field

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ContractModel,
    NonEmptyString,
)

MAX_DOCUMENT_SIZE = 10 * 1024 * 1024
MAX_IMAGE_SIZE = 5 * 1024 * 1024
MAX_IMAGES = 10

DocumentContentType = Literal[
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/tiff",
]

ImageContentType = Literal[
    "image/jpeg",
    "image/png",
]


class DocumentUploadRequest(ContractModel):
    content_type: DocumentContentType
    size_bytes: int = Field(
        strict=True,
        gt=0,
        le=MAX_DOCUMENT_SIZE,
    )


class ImageUploadRequest(ContractModel):
    content_type: ImageContentType
    size_bytes: int = Field(
        strict=True,
        gt=0,
        le=MAX_IMAGE_SIZE,
    )


class CreateUploadsRequest(ContractModel):
    claimant_id: NonEmptyString
    document: DocumentUploadRequest
    images: list[ImageUploadRequest] = Field(
        min_length=1,
        max_length=MAX_IMAGES,
    )


class PresignedUpload(ContractModel):
    bucket: NonEmptyString
    key: NonEmptyString
    url: NonEmptyString
    method: Literal["PUT"] = "PUT"
    headers: dict[str, str]
    size_bytes: int = Field(gt=0)
    expires_in: int = Field(gt=0)


class CreateUploadsResponse(ContractModel):
    claim_id: ClaimId
    claimant_id: NonEmptyString
    document: PresignedUpload
    images: list[PresignedUpload] = Field(
        min_length=1,
        max_length=MAX_IMAGES,
    )


class UploadedFile(ContractModel):
    key: NonEmptyString
    version_id: NonEmptyString


class SubmitClaimRequest(ContractModel):
    claimant_id: NonEmptyString
    document: UploadedFile
    images: list[UploadedFile] = Field(
        min_length=1,
        max_length=MAX_IMAGES,
    )


class SubmitClaimResponse(ContractModel):
    claim_id: ClaimId
    status: Literal["accepted"] = "accepted"
    manifest_key: NonEmptyString
    manifest_version_id: NonEmptyString
    already_submitted: bool = False
