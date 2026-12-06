from typing import Self

from pydantic import Field, model_validator

from src.contracts.claim import ClaimId
from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
    S3ObjectReference,
)
from src.contracts.enums import DamageType, ProcessingStatus


class BoundingBox(ContractModel):
    x_min: ConfidenceScore
    y_min: ConfidenceScore
    x_max: ConfidenceScore
    y_max: ConfidenceScore

    @model_validator(mode="after")
    def validate_coordinates(self) -> Self:
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be less than x_max")

        if self.y_min >= self.y_max:
            raise ValueError("y_min must be less than y_max")

        return self

    @property
    def area(self) -> float:
        """
        Compute normalized bounding box area.
        
        Returns area in [0, 1] since coordinates are normalized.
        Available for downstream filtering or weighting logic.
        Currently unused by detector but provided for extensibility.
        """
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)


class DamageDetection(ContractModel):
    damage_type: DamageType
    confidence: ConfidenceScore
    bounding_box: BoundingBox


class ImageAnalysisResult(ContractModel):
    image: S3ObjectReference
    status: ProcessingStatus

    detections: list[DamageDetection] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)


class VisionResult(ContractModel):
    schema_version: str = "1.0"

    claim_id: ClaimId
    status: ProcessingStatus
    model_version: str

    images: list[ImageAnalysisResult] = Field(default_factory=list)

    overall_confidence: ConfidenceScore | None = None

    warnings: list[str] = Field(default_factory=list)
    raw_result: S3ObjectReference | None = None

    processing_time_ms: int = Field(default=0, ge=0)
