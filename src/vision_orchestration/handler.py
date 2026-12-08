"""Lightweight orchestration of asynchronous SageMaker vision inference."""

import hashlib
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from botocore.exceptions import ClientError
from pydantic import TypeAdapter

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ProcessingStatus
from src.contracts.vision import VisionResult
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage

CLAIM_ID_ADAPTER = TypeAdapter(ClaimId)
IMAGE_LIST_ADAPTER = TypeAdapter(list[S3ObjectReference])


def validate_images(claim_id: str, values: Any) -> list[S3ObjectReference]:
    images = IMAGE_LIST_ADAPTER.validate_python(values)
    if not 1 <= len(images) <= 10:
        raise ValueError("Expected one to ten images")
    seen = set()
    for image in images:
        if image.bucket != get_settings().claims_bucket:
            raise ValueError("Unexpected image bucket")
        if not image.key.startswith(f"claims/{claim_id}/images/"):
            raise ValueError("Image outside claim prefix")
        if not image.version_id or image.version_id.strip() in {"", "null"}:
            raise ValueError("Image version ID is required")
        identity = (image.bucket, image.key)
        if identity in seen:
            raise ValueError("Duplicate image key")
        seen.add(identity)
    return images


def parse_location(uri: str, prefix: str) -> tuple[str, str]:
    location = urlparse(uri)
    key = location.path.lstrip("/")
    if (
        location.scheme != "s3"
        or location.netloc != get_settings().claims_bucket
        or not key.startswith(prefix)
        or key == prefix
        or location.query
        or location.fragment
    ):
        raise ValueError("Unexpected SageMaker result location")
    return location.netloc, key


def find_result(uri: str, prefix: str) -> S3ObjectReference | None:
    bucket, key = parse_location(uri, prefix)
    try:
        response = get_aws_client("s3").head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    version = response.get("VersionId")
    if not version or version == "null":
        raise ValueError("SageMaker result is not versioned")
    return S3ObjectReference(bucket=bucket, key=key, version_id=version)


def handle_start(event: dict[str, Any]) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(event["claim_id"])
    images = validate_images(claim_id, event["images"])
    execution_id = event["execution_id"]
    if not isinstance(execution_id, str) or not execution_id.strip():
        raise ValueError("Execution ID is required")
    settings = get_settings()
    if not settings.vision_endpoint_name:
        raise ValueError("Vision endpoint name is required")

    # SageMaker InferenceId is a correlation ID, not an idempotency token.
    # Each submission gets its own immutable-by-convention input key.
    execution_hash = hashlib.sha256(execution_id.encode()).hexdigest()[:16]
    inference_id = uuid4().hex
    key = f"vision-async/input/{claim_id}/{execution_hash}/{inference_id}.json"
    payload = {
        "claim_id": claim_id,
        "images": [image.model_dump(mode="json") for image in images],
    }
    reference = S3Storage().upload_json(payload, key)
    response = get_aws_client("sagemaker-runtime").invoke_endpoint_async(
        EndpointName=settings.vision_endpoint_name,
        InputLocation=f"s3://{reference.bucket}/{reference.key}",
        ContentType="application/json",
        Accept="application/json",
        InferenceId=inference_id,
        InvocationTimeoutSeconds=120,
        RequestTTLSeconds=300,
    )
    output = response["OutputLocation"]
    failure = response["FailureLocation"]
    parse_location(output, "vision-async/output/")
    parse_location(failure, "vision-async/failure/")
    return {
        "claim_id": claim_id,
        "inference_id": response["InferenceId"],
        "status": "SUBMITTED",
        "output_location": output,
        "failure_location": failure,
        "input_reference": reference.model_dump(mode="json"),
    }


def handle_poll(event: dict[str, Any]) -> dict[str, Any]:
    failure = find_result(event["failure_location"], "vision-async/failure/")
    if failure is not None:
        return {
            "status": "FAILED",
            "failure_reference": failure.model_dump(mode="json"),
        }
    output = find_result(event["output_location"], "vision-async/output/")
    if output is None:
        return {"status": "IN_PROGRESS"}
    return {
        "status": "SUCCEEDED",
        "output_reference": output.model_dump(mode="json"),
    }


def handle_finalize(event: dict[str, Any]) -> dict[str, Any]:
    claim_id = CLAIM_ID_ADAPTER.validate_python(event["claim_id"])
    images = validate_images(claim_id, event["images"])
    inference_id = CLAIM_ID_ADAPTER.validate_python(event["inference_id"])
    raw = S3ObjectReference.model_validate(event["output_reference"])
    bucket, key = parse_location(event["output_location"], "vision-async/output/")
    if (raw.bucket, raw.key) != (bucket, key):
        raise ValueError("Output reference does not match inference location")
    if not raw.version_id or raw.version_id.strip() in {"", "null"}:
        raise ValueError("Output version ID is required")

    storage = S3Storage()
    result = VisionResult.model_validate(storage.download_json(raw))
    if result.schema_version != "1.0" or result.claim_id != claim_id:
        raise ValueError("Unexpected vision schema or claim ID")

    def identity(ref: S3ObjectReference) -> tuple[str, str, str | None]:
        return ref.bucket, ref.key, ref.version_id

    expected = {identity(image) for image in images}
    actual = {identity(item.image) for item in result.images}
    if len(result.images) != len(images) or actual != expected:
        raise ValueError("Vision result does not cover the exact submitted images")
    if result.status == ProcessingStatus.SUCCESS and any(
        item.status != ProcessingStatus.SUCCESS for item in result.images
    ):
        raise ValueError("Inconsistent vision processing status")

    result.raw_result = raw
    reference = storage.upload_json(
        result.model_dump(mode="json"),
        f"claims/{claim_id}/results/vision/{inference_id}/vision_result.json",
    )
    return {
        "claim_id": claim_id,
        "inference_id": inference_id,
        "status": result.status.value,
        "result_reference": reference.model_dump(mode="json"),
    }


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    action = event.get("action")
    if action == "start":
        return handle_start(event)
    if action == "poll":
        return handle_poll(event)
    if action == "finalize":
        return handle_finalize(event)
    raise ValueError(f"Unsupported vision action: {action}")
