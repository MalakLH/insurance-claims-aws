from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

ConfidenceScore = Annotated[
    float,
    Field(ge=0.0, le=1.0, allow_inf_nan=False),
]

NonEmptyString = Annotated[
    str,
    Field(min_length=1),
]


class ContractModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class S3ObjectReference(ContractModel):
    bucket: NonEmptyString
    key: NonEmptyString
    version_id: str | None = None

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"
