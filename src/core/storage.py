import json
import mimetypes
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from src.contracts.common import S3ObjectReference
from src.core.aws import get_aws_client
from src.core.config import get_settings


class S3Storage:
    """Reusable storage service for claim-related S3 objects."""

    def __init__(self, bucket: str | None = None) -> None:
        self.bucket = bucket if bucket is not None else get_settings().claims_bucket

        if not self.bucket or not self.bucket.strip():
            raise ValueError("S3 bucket is not configured")

        self.client = get_aws_client("s3")

    @staticmethod
    def _validate_key(key: str) -> None:
        if not key or not key.strip():
            raise ValueError("S3 object key cannot be empty")

        if key.startswith("/"):
            raise ValueError("S3 object key cannot start with a slash")

        if "\\" in key:
            raise ValueError("S3 object key must use forward slashes")

        if any(part in {".", ".."} for part in key.split("/")):
            raise ValueError("Relative path segments are not allowed")

        if len(key.encode("utf-8")) > 1024:
            raise ValueError("S3 object key is too long")

    def upload_file(
        self,
        file_path: str | Path,
        key: str,
        content_type: str | None = None,
    ) -> S3ObjectReference:
        """Upload a local file and return its S3 reference."""
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        resolved_type = (
            content_type
            or mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )

        self._validate_key(key)

        with path.open("rb") as file:
            response = self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=file,
                ContentType=resolved_type,
            )

        return S3ObjectReference(
            bucket=self.bucket,
            key=key,
            version_id=response.get("VersionId"),
        )

    def upload_bytes(
        self,
        data: bytes,
        key: str,
        content_type: str = "application/octet-stream",
    ) -> S3ObjectReference:
        """Upload binary content to S3."""
        self._validate_key(key)

        response = self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

        return S3ObjectReference(
            bucket=self.bucket,
            key=key,
            version_id=response.get("VersionId"),
        )

    def upload_json(
        self,
        data: dict[str, Any] | list[Any],
        key: str,
    ) -> S3ObjectReference:
        """Serialize and upload JSON-compatible data."""
        payload = json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ).encode("utf-8")

        return self.upload_bytes(
            data=payload,
            key=key,
            content_type="application/json",
        )

    @staticmethod
    def _object_parameters(
        reference: S3ObjectReference,
    ) -> dict[str, str]:
        parameters = {
            "Bucket": reference.bucket,
            "Key": reference.key,
        }

        if reference.version_id:
            parameters["VersionId"] = reference.version_id

        return parameters

    def download_bytes(
        self,
        reference: S3ObjectReference,
    ) -> bytes:
        """Retrieve the contents of an S3 object."""
        response = self.client.get_object(**self._object_parameters(reference))

        body = response["Body"]

        try:
            return body.read()
        finally:
            body.close()

    def download_json(
        self,
        reference: S3ObjectReference,
    ) -> Any:
        """Download and deserialize a JSON object."""
        payload = self.download_bytes(reference)

        return json.loads(payload.decode("utf-8"))

    def object_exists(
        self,
        reference: S3ObjectReference,
    ) -> bool:
        """Check object availability without downloading it."""
        try:
            self.client.head_object(**self._object_parameters(reference))
        except ClientError as exc:
            error_code = exc.response["Error"]["Code"]

            if error_code in {
                "404",
                "NoSuchKey",
                "NoSuchVersion",
                "NotFound",
            }:
                return False

            raise

        return True
