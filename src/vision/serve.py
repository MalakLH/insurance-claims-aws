"""SageMaker BYOC HTTP server for vision inference."""

import json
import logging
import uuid

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError

from src.contracts.claim import ClaimId
from src.contracts.common import S3ObjectReference
from src.vision.detector import DEFAULT_WEIGHTS, DamageDetector

logger = logging.getLogger(__name__)
app = FastAPI(title="Vision Inference Service")
_detector: DamageDetector | None = None
_claim_id_adapter = TypeAdapter(ClaimId)


@app.on_event("startup")
async def startup():
    """Initialize detector on startup."""
    global _detector
    logger.info("Starting Vision Inference Service")
    _detector = DamageDetector(DEFAULT_WEIGHTS)
    if not _detector.is_loaded:
        logger.warning("Model weights not found — serving in fallback mode")
    else:
        logger.info("Model loaded successfully")


@app.get("/ping")
async def ping():
    """Report model readiness to SageMaker."""
    if _detector is None or not _detector.is_loaded:
        return Response(
            status_code=503,
            content='{"status": "unhealthy"}',
            media_type="application/json",
        )
    return {"status": "healthy", "model_version": "yolo_cardd_v1"}


@app.post("/invocations")
async def invocations(request: Request):
    """Accept raw images, legacy S3 URIs, or versioned S3 references."""
    if _detector is None:
        raise HTTPException(status_code=503, detail="Detector not initialized")

    content_type = request.headers.get("content-type", "").lower()
    body = await request.body()
    is_jpeg = body[:2] == b"\xff\xd8"
    is_png = body[:8] == b"\x89PNG\r\n\x1a\n"
    image_sources: list[str | bytes | S3ObjectReference]

    try:
        if is_jpeg or is_png or content_type.startswith("image/"):
            claim_id = _claim_id_adapter.validate_python(
                request.headers.get("X-Claim-Id", str(uuid.uuid4()))
            )
            if not body:
                raise ValueError("Image body is empty")
            image_sources = [body]
        else:
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON payload must be an object")

            if "images" in payload:
                if "image_uris" in payload:
                    raise ValueError("Provide images or image_uris, not both")
                claim_id = _claim_id_adapter.validate_python(payload.get("claim_id"))
                images = payload["images"]
                if not isinstance(images, list) or not 1 <= len(images) <= 10:
                    raise ValueError("images must contain 1 to 10 references")
                references = [S3ObjectReference.model_validate(item) for item in images]
                for ref in references:
                    if (
                        not ref.version_id
                        or not ref.version_id.strip()
                        or ref.version_id == "null"
                    ):
                        raise ValueError("Every image requires a valid version_id")
                identities = {(ref.bucket, ref.key) for ref in references}
                if len(identities) != len(references):
                    raise ValueError("Duplicate image keys are not allowed")
                image_sources = list(references)
            else:
                claim_id = _claim_id_adapter.validate_python(
                    payload.get("claim_id", str(uuid.uuid4()))
                )
                image_uris = payload.get("image_uris", [])
                if not isinstance(image_uris, list) or len(image_uris) > 10:
                    raise ValueError("image_uris must be a list of at most 10 URIs")
                if any(
                    not isinstance(uri, str) or not uri.startswith("s3://")
                    for uri in image_uris
                ):
                    raise ValueError("image_uris must contain S3 URIs")
                image_sources = list(image_uris)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = await run_in_threadpool(
        _detector.detect, claim_id=claim_id, image_sources=image_sources
    )
    return JSONResponse(content=result.model_dump(mode="json"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
