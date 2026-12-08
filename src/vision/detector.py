"""
YOLOv11n damage detection module with CPU-optimized inference.

Supports local file paths, raw image bytes, S3 URIs, and versioned S3
references. Maps YOLO class IDs to DamageType enums and normalizes
bounding boxes to [0, 1] coordinates.
"""

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from src.contracts.common import S3ObjectReference
from src.contracts.enums import DamageType, ProcessingStatus
from src.contracts.vision import (
    BoundingBox,
    DamageDetection,
    ImageAnalysisResult,
    VisionResult,
)

logger = logging.getLogger(__name__)

# YOLO class ID to DamageType mapping
CLASS_ID_TO_DAMAGE_TYPE = {
    0: DamageType.DENT,
    1: DamageType.SCRATCH,
    2: DamageType.CRACK,
    3: DamageType.GLASS_SHATTER,
    4: DamageType.LAMP_BROKEN,
    5: DamageType.TIRE_FLAT,
}

MODEL_VERSION = "yolo_cardd_v1"
DEFAULT_WEIGHTS = "artifacts/yolo_cardd_v1/weights/best.pt"


def load_model(weights_path: str = DEFAULT_WEIGHTS) -> Any | None:
    """
    Load YOLOv11n model from weights file.

    Args:
        weights_path: Path to YOLO weights (.pt file)

    Returns:
        YOLO model instance or None if weights missing or import fails
    """
    try:
        from ultralytics import YOLO

        if not Path(weights_path).exists():
            logger.warning(f"Model weights not found at {weights_path}")
            return None

        logger.info(f"Loading YOLO model from {weights_path}")
        model = YOLO(weights_path)
        return model

    except ImportError as e:
        logger.warning(f"Failed to import ultralytics: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to load model from {weights_path}: {e}")
        return None


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    """
    Parse S3 URI into bucket and key components.

    Args:
        s3_uri: S3 URI in format s3://bucket/key/path

    Returns:
        Tuple of (bucket, key)

    Raises:
        ValueError: If URI is not a valid s3:// format
    """
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI format: {s3_uri}")

    parts = s3_uri[5:].split("/", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid S3 URI format: {s3_uri}")

    bucket, key = parts
    if not bucket or not key:
        raise ValueError(f"Invalid S3 URI format: {s3_uri}")

    return bucket, key


def download_s3_image(
    s3_uri: str,
    version_id: str | None = None,
) -> bytes:
    """Download an S3 image, optionally using its exact version."""
    import boto3

    bucket, key = parse_s3_uri(s3_uri)
    params = {"Bucket": bucket, "Key": key}
    if version_id is not None:
        params["VersionId"] = version_id

    logger.debug("Downloading s3://%s/%s version=%s", bucket, key, version_id)
    s3_client = boto3.client("s3")
    response = s3_client.get_object(**params)
    try:
        return response["Body"].read()
    finally:
        response["Body"].close()


def detect_damage(
    claim_id: str,
    image_sources: list[str | bytes | S3ObjectReference],
    model: Any | None,
) -> VisionResult:
    """
    Run damage detection on multiple images.

    Empty image_sources list is treated as successful no-op with warning.

    Args:
        claim_id: Claim identifier
        image_sources: Local paths, raw bytes, S3 URIs, or versioned S3 references
        model: Loaded YOLO model instance (or None for fallback mode)

    Returns:
        VisionResult with detections and metadata
    """
    start_time = time.time()

    # Fallback when model is not loaded
    if model is None:
        logger.warning("Model not loaded - returning FAILED status")
        elapsed_ms = int((time.time() - start_time) * 1000)
        return VisionResult(
            claim_id=claim_id,
            status=ProcessingStatus.FAILED,
            model_version=MODEL_VERSION,
            images=[],
            warnings=["Model weights not found"],
            processing_time_ms=elapsed_ms,
        )

    # Handle empty image_sources list
    if not image_sources:
        logger.warning("No images provided for processing")
        elapsed_ms = int((time.time() - start_time) * 1000)
        return VisionResult(
            claim_id=claim_id,
            status=ProcessingStatus.SUCCESS,
            model_version=MODEL_VERSION,
            images=[],
            warnings=["No images provided for processing"],
            processing_time_ms=elapsed_ms,
        )

    image_results: list[ImageAnalysisResult] = []
    processing_warnings: list[str] = []

    for image_idx, source in enumerate(image_sources):
        temp_file = None
        try:
            # Determine source type and prepare for inference
            inference_path = None
            bucket = "local"
            key = ""
            is_synthetic_ref = False
            version_id = None

            if isinstance(source, S3ObjectReference):
                bucket, key = source.bucket, source.key
                version_id = source.version_id
                if not version_id or not version_id.strip() or version_id == "null":
                    raise ValueError("A valid S3 version_id is required")

                image_bytes = download_s3_image(source.uri, version_id=version_id)
                with tempfile.NamedTemporaryFile(
                    suffix=".jpg", delete=False
                ) as temp_file:
                    temp_file.write(image_bytes)
                    inference_path = temp_file.name

            elif isinstance(source, bytes):
                key = f"bytes_{claim_id}_{image_idx}"
                is_synthetic_ref = True
                with tempfile.NamedTemporaryFile(
                    suffix=".jpg", delete=False
                ) as temp_file:
                    temp_file.write(source)
                    inference_path = temp_file.name

            elif isinstance(source, str):
                if source.startswith("s3://"):
                    bucket, key = parse_s3_uri(source)
                    image_bytes = download_s3_image(source)
                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg", delete=False
                    ) as temp_file:
                        temp_file.write(image_bytes)
                        inference_path = temp_file.name
                else:
                    inference_path = source
                    key = str(Path(source).resolve())
                    is_synthetic_ref = True

            else:
                warning = (
                    f"Unsupported source type at index {image_idx}: "
                    f"{type(source).__name__}"
                )
                logger.error(warning)
                processing_warnings.append(warning)
                continue

            # Run YOLO inference
            results = model.predict(
                source=inference_path,
                imgsz=640,
                conf=0.25,
                device="cpu",
                verbose=False,
            )

            # Process results
            detections: list[DamageDetection] = []

            for result in results:
                # Get image dimensions
                image_h, image_w = result.orig_shape  # (height, width)

                # Process each bounding box
                if hasattr(result, "boxes") and result.boxes is not None:
                    for box in result.boxes:
                        # Extract class ID, confidence, and coordinates
                        cls_id = int(box.cls.item())
                        conf = float(box.conf.item())

                        # Handle both tensor and list formats
                        xyxy_raw = box.xyxy[0]
                        if hasattr(xyxy_raw, "tolist"):
                            xyxy = xyxy_raw.tolist()  # Tensor -> list
                        else:
                            xyxy = xyxy_raw  # Already a list

                        # Normalize coordinates to [0, 1]
                        x_min = xyxy[0] / image_w
                        y_min = xyxy[1] / image_h
                        x_max = xyxy[2] / image_w
                        y_max = xyxy[3] / image_h

                        # Clamp to [0, 1]
                        x_min = max(0.0, min(1.0, x_min))
                        y_min = max(0.0, min(1.0, y_min))
                        x_max = max(0.0, min(1.0, x_max))
                        y_max = max(0.0, min(1.0, y_max))

                        # Skip degenerate boxes
                        if x_min >= x_max or y_min >= y_max:
                            logger.debug(
                                f"Skipping degenerate box: "
                                f"[{x_min}, {y_min}, {x_max}, {y_max}]"
                            )
                            continue

                        # Map class ID to damage type
                        damage_type = CLASS_ID_TO_DAMAGE_TYPE.get(cls_id)
                        if damage_type is None:
                            logger.warning(
                                f"Unknown class ID {cls_id}, skipping"
                            )
                            continue

                        # Create detection
                        detection = DamageDetection(
                            damage_type=damage_type,
                            confidence=conf,
                            bounding_box=BoundingBox(
                                x_min=x_min,
                                y_min=y_min,
                                x_max=x_max,
                                y_max=y_max,
                            ),
                        )
                        detections.append(detection)

            # Create image result
            image_warnings = []
            if is_synthetic_ref:
                image_warnings.append(
                    "Image processed from local source, S3 reference is synthetic"
                )

            image_result = ImageAnalysisResult(
                image=S3ObjectReference(
                    bucket=bucket, key=key, version_id=version_id
                ),
                status=ProcessingStatus.SUCCESS,
                detections=detections,
                warnings=image_warnings,
            )
            image_results.append(image_result)

        except Exception as e:
            logger.error(f"Failed to process image: {e}")
            # Add failed image result
            try:
                is_synthetic_ref = False
                version_id = None
                if isinstance(source, S3ObjectReference):
                    bucket, key = source.bucket, source.key
                    version_id = source.version_id
                elif isinstance(source, str) and source.startswith("s3://"):
                    bucket, key = parse_s3_uri(source)
                elif isinstance(source, str):
                    bucket, key = "local", str(Path(source).resolve())
                    is_synthetic_ref = True
                else:
                    bucket, key = "local", f"bytes_{claim_id}_{image_idx}"
                    is_synthetic_ref = True

                failure_warnings = [str(e)]
                if is_synthetic_ref:
                    failure_warnings.append(
                        "Image processed from local source, S3 reference is synthetic"
                    )

                image_results.append(
                    ImageAnalysisResult(
                        image=S3ObjectReference(
                            bucket=bucket, key=key, version_id=version_id
                        ),
                        status=ProcessingStatus.FAILED,
                        detections=[],
                        warnings=failure_warnings,
                    )
                )
            except Exception as reference_error:
                warning = (
                    f"Could not create failed image result for index "
                    f"{image_idx}: {reference_error}"
                )
                logger.error(warning)
                processing_warnings.append(warning)
        finally:
            # Clean up temp file in all cases (success, failure, or error)
            if temp_file is not None:
                try:
                    os.unlink(temp_file.name)
                except OSError as e:
                    logger.warning(f"Failed to delete temp file: {e}")

    # Compute overall confidence
    all_confidences = [
        detection.confidence
        for image in image_results
        for detection in image.detections
    ]
    overall_confidence = (
        sum(all_confidences) / len(all_confidences) if all_confidences else None
    )

    # Determine overall status
    success_count = sum(
        1
        for img in image_results
        if img.status == ProcessingStatus.SUCCESS
    )
    if success_count == len(image_sources):
        status = ProcessingStatus.SUCCESS
    elif success_count == 0:
        status = ProcessingStatus.FAILED
    else:
        status = ProcessingStatus.PARTIAL

    # Compute elapsed time
    elapsed_ms = int((time.time() - start_time) * 1000)

    return VisionResult(
        claim_id=claim_id,
        status=status,
        model_version=MODEL_VERSION,
        images=image_results,
        overall_confidence=overall_confidence,
        warnings=processing_warnings,
        processing_time_ms=elapsed_ms,
    )


class DamageDetector:
    """
    Wrapper class for damage detection with model lifecycle management.
    """

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS):
        """
        Initialize detector with model weights.

        Args:
            weights_path: Path to YOLO weights file
        """
        self.weights_path = weights_path
        self.model = load_model(weights_path)

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded successfully."""
        return self.model is not None

    def detect(
        self, claim_id: str, image_sources: list[str | bytes | S3ObjectReference]
    ) -> VisionResult:
        """
        Run damage detection on images.

        Args:
            claim_id: Claim identifier
            image_sources: Local paths, raw bytes, S3 URIs, or versioned S3 references

        Returns:
            VisionResult with detections
        """
        return detect_damage(claim_id, image_sources, self.model)
