"""
Overlap-aware visual severity scoring for insurance claim damage assessment.

This module implements a 2D grid rasterization approach to compute visual severity
scores from YOLO-detected damage bounding boxes, ensuring overlapping regions are
not double-counted. Each damage type contributes a weighted severity value, and
the final score is normalized to [0, 1] and mapped to categorical severity levels.
"""

import numpy as np

from src.contracts.enums import DamageType, SeverityLevel
from src.contracts.scoring import SeverityResult
from src.contracts.vision import VisionResult

# Damage type severity weights based on repair cost and safety impact
# Higher weights indicate more severe damage types
DAMAGE_SEVERITY_WEIGHTS = {
    DamageType.GLASS_SHATTER: 1.5,  # Safety-critical: visibility obstruction
    DamageType.TIRE_FLAT: 1.4,      # Safety-critical: vehicle operability
    DamageType.LAMP_BROKEN: 1.3,    # Safety-critical: visibility to others
    DamageType.DENT: 1.0,            # Moderate: structural/cosmetic
    DamageType.CRACK: 0.9,           # Moderate: potential for propagation
    DamageType.SCRATCH: 0.6,         # Minor: primarily cosmetic
}

# Grid resolution for overlap-aware rasterization
GRID_SIZE = 100

# Severity level thresholds based on normalized damage extent
SEVERITY_THRESHOLDS = {
    SeverityLevel.LOW: 0.0,       # [0.0, 0.15)
    SeverityLevel.MODERATE: 0.15, # [0.15, 0.35)
    SeverityLevel.HIGH: 0.35,     # [0.35, 0.60)
    SeverityLevel.CRITICAL: 0.60, # [0.60, 1.0]
}


def compute_overlap_aware_severity(vision_result: VisionResult) -> float:
    """
    Compute overlap-aware visual severity score using 2D grid rasterization.

    This function creates a 100x100 grid representing the normalized image space
    (coordinates 0-1 for both x and y axes). Each damage detection's bounding box
    is rasterized onto the grid, with each affected cell taking the maximum weight
    among all overlapping detections (damage_type_weight * detection_confidence).

    This approach ensures that:
    1. Overlapping damage regions are counted only once per cell
    2. The most severe damage type governs each grid cell
    3. Detection confidence attenuates the contribution

    Args:
        vision_result: VisionResult containing detected damage bounding boxes

    Returns:
        Normalized severity score in [0.0, 1.0], where:
        - 0.0 = no damage detected
        - 1.0 = maximum possible damage (entire image covered with highest-weight damage)
    """
    # Initialize grid with zeros
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    # Rasterize all detections across all images
    for image_result in vision_result.images:
        for detection in image_result.detections:
            # Get damage type weight
            damage_weight = DAMAGE_SEVERITY_WEIGHTS.get(
                detection.damage_type, 1.0
            )

            # Compute weighted severity for this detection
            weighted_severity = damage_weight * detection.confidence

            # Convert normalized bounding box coordinates to grid indices
            bbox = detection.bounding_box
            x_min_idx = int(bbox.x_min * GRID_SIZE)
            x_max_idx = int(bbox.x_max * GRID_SIZE)
            y_min_idx = int(bbox.y_min * GRID_SIZE)
            y_max_idx = int(bbox.y_max * GRID_SIZE)

            # Clamp to valid grid range
            x_min_idx = max(0, min(x_min_idx, GRID_SIZE - 1))
            x_max_idx = max(0, min(x_max_idx, GRID_SIZE))
            y_min_idx = max(0, min(y_min_idx, GRID_SIZE - 1))
            y_max_idx = max(0, min(y_max_idx, GRID_SIZE))

            # Mark grid cells with maximum weight (handles overlaps)
            grid[y_min_idx:y_max_idx, x_min_idx:x_max_idx] = np.maximum(
                grid[y_min_idx:y_max_idx, x_min_idx:x_max_idx],
                weighted_severity,
            )

    # Normalize score by grid area and maximum possible weight
    total_weighted_area = np.sum(grid)
    max_possible_weight = max(DAMAGE_SEVERITY_WEIGHTS.values())
    grid_area = GRID_SIZE * GRID_SIZE

    normalized_score = total_weighted_area / (grid_area * max_possible_weight)

    # Clamp to [0, 1] to handle any numerical edge cases
    return float(np.clip(normalized_score, 0.0, 1.0))


def map_severity_level(score: float) -> SeverityLevel:
    """
    Map continuous severity score to categorical severity level.

    Thresholds are calibrated based on typical damage patterns:
    - LOW: minimal cosmetic damage (< 15% coverage)
    - MODERATE: noticeable damage requiring repair (15-35%)
    - HIGH: significant structural/safety damage (35-60%)
    - CRITICAL: extensive damage affecting vehicle operability (≥ 60%)

    Args:
        score: Normalized severity score in [0.0, 1.0]

    Returns:
        SeverityLevel enum value
    """
    if score < SEVERITY_THRESHOLDS[SeverityLevel.MODERATE]:
        return SeverityLevel.LOW
    elif score < SEVERITY_THRESHOLDS[SeverityLevel.HIGH]:
        return SeverityLevel.MODERATE
    elif score < SEVERITY_THRESHOLDS[SeverityLevel.CRITICAL]:
        return SeverityLevel.HIGH
    else:
        return SeverityLevel.CRITICAL


def score_visual_severity(vision_result: VisionResult) -> SeverityResult:
    """
    Compute visual severity score and return complete SeverityResult.

    This is the main entry point for visual severity assessment. It orchestrates
    the overlap-aware severity computation, level mapping, and result packaging
    according to the SeverityResult contract.

    Args:
        vision_result: VisionResult from YOLO damage detection

    Returns:
        SeverityResult with:
        - score: normalized severity in [0, 1]
        - level: categorical severity level
        - confidence: inherited from vision_result.overall_confidence
        - explanations: human-readable summary of detection counts
    """
    # Compute overlap-aware severity score
    severity_score = compute_overlap_aware_severity(vision_result)

    # Map to categorical level
    severity_level = map_severity_level(severity_score)

    # Count total detections for explanation
    total_detections = sum(
        len(image.detections) for image in vision_result.images
    )

    # Build explanation
    if total_detections == 0:
        explanation = "No damage detections found"
    else:
        explanation = (
            f"{total_detections} damage detection"
            f"{'s' if total_detections != 1 else ''} "
            f"across {len(vision_result.images)} image"
            f"{'s' if len(vision_result.images) != 1 else ''}"
        )

    return SeverityResult(
        score=severity_score,
        level=severity_level,
        model_version="heuristic_v1",
        method="heuristic",
        confidence=vision_result.overall_confidence,
        explanations=[explanation],
    )
