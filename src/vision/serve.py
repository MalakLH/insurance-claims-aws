"""
SageMaker BYOC HTTP server for vision inference.

Implements AWS SageMaker inference endpoints specification:
- GET /ping: Health check
- POST /invocations: Run inference on images
"""

import logging
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from src.vision.detector import DEFAULT_WEIGHTS, DamageDetector

logger = logging.getLogger(__name__)

app = FastAPI(title="Vision Inference Service")
_detector: DamageDetector | None = None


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
    """
    Health check endpoint required by SageMaker.

    Returns:
        200 if model is loaded and healthy
        503 if model is not initialized
    """
    if _detector is None or not _detector.is_loaded:
        return Response(
            status_code=503,
            content='{"status": "unhealthy"}',
            media_type="application/json",
        )

    return {"status": "healthy", "model_version": "yolo_cardd_v1"}


@app.post("/invocations")
async def invocations(request: Request):
    """
    Inference endpoint required by SageMaker.

    Accepts:
    - Raw image bytes (image/jpeg, image/png, or application/octet-stream)
    - JSON payload with claim_id and image_uris

    Returns:
        VisionResult as JSON
    """
    content_type = request.headers.get("content-type", "")
    body = await request.body()

    # Try to detect if body is raw image bytes (starts with JPEG/PNG magic bytes)
    is_jpeg = body[:2] == b'\xff\xd8'
    is_png = body[:8] == b'\x89PNG\r\n\x1a\n'
    
    if is_jpeg or is_png or content_type.startswith("image/"):
        # Raw image bytes
        claim_id = request.headers.get("X-Claim-Id", str(uuid.uuid4()))
        result = _detector.detect(claim_id=claim_id, image_sources=[body])
    else:
        # JSON payload with image URIs
        import json
        payload = json.loads(body.decode("utf-8"))
        claim_id = payload.get("claim_id", str(uuid.uuid4()))
        image_uris = payload.get("image_uris", [])
        result = _detector.detect(claim_id=claim_id, image_sources=image_uris)

    return JSONResponse(content=result.model_dump(mode="json"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
