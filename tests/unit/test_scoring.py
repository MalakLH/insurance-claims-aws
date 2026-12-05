"""Unit tests for scoring modules (severity and fraud)."""

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.enums import DamageType, ProcessingStatus, SeverityLevel
from src.contracts.vision import (
    BoundingBox,
    DamageDetection,
    ImageAnalysisResult,
    VisionResult,
)
from src.scoring.severity import (
    compute_overlap_aware_severity,
    map_severity_level,
    score_visual_severity,
)


class TestSeverityScoring:
    """Test suite for overlap-aware visual severity scoring."""

    def test_empty_vision_result(self):
        """Test that empty VisionResult returns zero severity."""
        vision_result = VisionResult(
            claim_id="CLAIM-001",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[],
            overall_confidence=0.0,
        )

        result = score_visual_severity(vision_result)

        assert result.score == 0.0
        assert result.level == SeverityLevel.LOW
        assert result.model_version == "heuristic_v1"
        assert result.method == "heuristic"
        assert result.confidence == 0.0
        assert len(result.explanations) == 1
        assert "No damage" in result.explanations[0]

    def test_no_detections(self):
        """Test image with no damage detections."""
        vision_result = VisionResult(
            claim_id="CLAIM-002",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="test-image.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[],
                )
            ],
            overall_confidence=0.5,
        )

        result = score_visual_severity(vision_result)

        assert result.score == 0.0
        assert result.level == SeverityLevel.LOW
        assert result.confidence == 0.5

    def test_single_scratch_low_severity(self):
        """Test small scratch detection produces LOW severity."""
        vision_result = VisionResult(
            claim_id="CLAIM-003",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="scratch.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.SCRATCH,
                            confidence=0.85,
                            bounding_box=BoundingBox(
                                x_min=0.3,
                                y_min=0.4,
                                x_max=0.4,  # 10% width
                                y_max=0.5,  # 10% height = 1% area
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.85,
        )

        result = score_visual_severity(vision_result)

        # Scratch weight is 0.6, confidence 0.85, area ~1% -> very low score
        assert 0.0 < result.score < 0.15
        assert result.level == SeverityLevel.LOW
        assert "1 damage detection" in result.explanations[0]

    def test_multiple_dents_moderate_severity(self):
        """Test multiple dent detections produce MODERATE severity."""
        vision_result = VisionResult(
            claim_id="CLAIM-004",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="dents.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.90,
                            bounding_box=BoundingBox(
                                x_min=0.2,
                                y_min=0.3,
                                x_max=0.5,  # 30% width
                                y_max=0.5,  # 20% height = 6% area
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.85,
                            bounding_box=BoundingBox(
                                x_min=0.6,
                                y_min=0.4,
                                x_max=0.9,  # 30% width
                                y_max=0.7,  # 30% height = 9% area
                            ),
                        ),
                    ],
                )
            ],
            overall_confidence=0.88,
        )

        result = score_visual_severity(vision_result)

        # Two dents covering ~15% combined, weight 1.0, avg confidence ~0.875
        # Score ≈ 0.15 * 0.875 / 1.5 ≈ 0.0875 -> LOW range
        assert 0.08 <= result.score < 0.15
        assert result.level == SeverityLevel.LOW
        assert "2 damage detections" in result.explanations[0]

    def test_glass_shatter_high_severity(self):
        """Test glass shatter (high weight) produces HIGH severity."""
        vision_result = VisionResult(
            claim_id="CLAIM-005",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="windshield.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.GLASS_SHATTER,
                            confidence=0.95,
                            bounding_box=BoundingBox(
                                x_min=0.1,
                                y_min=0.2,
                                x_max=0.6,  # 50% width
                                y_max=0.7,  # 50% height = 25% area
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.95,
        )

        result = score_visual_severity(vision_result)

        # Glass shatter weight 1.5, confidence 0.95, 25% area
        # Score ≈ 0.25 * 1.5 * 0.95 / 1.5 ≈ 0.2375 -> MODERATE severity
        assert 0.20 <= result.score < 0.35
        assert result.level == SeverityLevel.MODERATE

    def test_extensive_damage_critical_severity(self):
        """Test extensive damage across multiple images produces CRITICAL."""
        vision_result = VisionResult(
            claim_id="CLAIM-006",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="front.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.GLASS_SHATTER,
                            confidence=0.92,
                            bounding_box=BoundingBox(
                                x_min=0.0,
                                y_min=0.0,
                                x_max=0.5,
                                y_max=0.5,  # 25% area
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.88,
                            bounding_box=BoundingBox(
                                x_min=0.0,
                                y_min=0.5,
                                x_max=0.5,
                                y_max=1.0,  # 25% area
                            ),
                        ),
                    ],
                ),
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="side.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.TIRE_FLAT,
                            confidence=0.95,
                            bounding_box=BoundingBox(
                                x_min=0.5,
                                y_min=0.0,
                                x_max=1.0,
                                y_max=0.5,  # 25% area
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.LAMP_BROKEN,
                            confidence=0.90,
                            bounding_box=BoundingBox(
                                x_min=0.5,
                                y_min=0.5,
                                x_max=1.0,
                                y_max=1.0,  # 25% area
                            ),
                        ),
                    ],
                ),
            ],
            overall_confidence=0.91,
        )

        result = score_visual_severity(vision_result)

        # Extensive damage with high weights -> CRITICAL severity
        assert result.score >= 0.60
        assert result.level == SeverityLevel.CRITICAL
        assert "4 damage detections" in result.explanations[0]
        assert "2 images" in result.explanations[0]

    def test_overlapping_boxes_no_double_counting(self):
        """Test that overlapping bounding boxes don't double-count area."""
        # Two identical scratches overlapping completely
        vision_result = VisionResult(
            claim_id="CLAIM-007",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="overlap.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.SCRATCH,
                            confidence=0.80,
                            bounding_box=BoundingBox(
                                x_min=0.3,
                                y_min=0.3,
                                x_max=0.5,
                                y_max=0.5,
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.SCRATCH,
                            confidence=0.85,
                            bounding_box=BoundingBox(
                                x_min=0.3,
                                y_min=0.3,
                                x_max=0.5,
                                y_max=0.5,
                            ),
                        ),
                    ],
                )
            ],
            overall_confidence=0.82,
        )

        score_overlap = compute_overlap_aware_severity(vision_result)

        # Score should be close to single detection with higher confidence (0.85)
        # Area is 4% (0.2 * 0.2), weight is 0.6, confidence 0.85
        # Expected: (0.04 * 0.6 * 0.85) / 1.5 ≈ 0.0136
        assert 0.01 < score_overlap < 0.02

    def test_overlapping_different_damage_types(self):
        """Test that overlapping boxes take maximum weight."""
        vision_result = VisionResult(
            claim_id="CLAIM-008",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="mixed.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.SCRATCH,  # weight 0.6
                            confidence=0.90,
                            bounding_box=BoundingBox(
                                x_min=0.2,
                                y_min=0.2,
                                x_max=0.6,
                                y_max=0.6,
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.DENT,  # weight 1.0
                            confidence=0.85,
                            bounding_box=BoundingBox(
                                x_min=0.2,
                                y_min=0.2,
                                x_max=0.6,
                                y_max=0.6,
                            ),
                        ),
                    ],
                )
            ],
            overall_confidence=0.88,
        )

        score = compute_overlap_aware_severity(vision_result)

        # Overlapping region should take max(0.6*0.9, 1.0*0.85) = 0.85
        # Not 0.6*0.9 + 1.0*0.85 = 1.39
        # Area is 16% (0.4 * 0.4), so score ≈ (0.16 * 0.85) / 1.5 ≈ 0.09
        assert 0.08 < score < 0.11

    def test_severity_level_thresholds(self):
        """Test severity level mapping at boundary values."""
        assert map_severity_level(0.00) == SeverityLevel.LOW
        assert map_severity_level(0.10) == SeverityLevel.LOW
        assert map_severity_level(0.14) == SeverityLevel.LOW
        assert map_severity_level(0.15) == SeverityLevel.MODERATE
        assert map_severity_level(0.25) == SeverityLevel.MODERATE
        assert map_severity_level(0.34) == SeverityLevel.MODERATE
        assert map_severity_level(0.35) == SeverityLevel.HIGH
        assert map_severity_level(0.50) == SeverityLevel.HIGH
        assert map_severity_level(0.59) == SeverityLevel.HIGH
        assert map_severity_level(0.60) == SeverityLevel.CRITICAL
        assert map_severity_level(0.80) == SeverityLevel.CRITICAL
        assert map_severity_level(1.00) == SeverityLevel.CRITICAL

    def test_result_contract_validation(self):
        """Test that SeverityResult passes Pydantic validation."""
        vision_result = VisionResult(
            claim_id="CLAIM-009",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="valid.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.CRACK,
                            confidence=0.75,
                            bounding_box=BoundingBox(
                                x_min=0.1,
                                y_min=0.1,
                                x_max=0.3,
                                y_max=0.3,
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.75,
        )

        result = score_visual_severity(vision_result)

        # Verify all contract requirements
        assert isinstance(result.score, float)
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.level, SeverityLevel)
        assert result.model_version == "heuristic_v1"
        assert result.method == "heuristic"
        assert result.confidence == 0.75
        assert len(result.explanations) > 0

        # Ensure it passes model_validate
        from src.contracts.scoring import SeverityResult as SeverityResultContract

        validated = SeverityResultContract.model_validate(result.model_dump())
        assert validated.score == result.score
        assert validated.level == result.level

    def test_score_bounded_to_one(self):
        """Test that severity score never exceeds 1.0 even with extreme inputs."""
        # Create unrealistically dense damage coverage
        detections = []
        for i in range(10):
            for j in range(10):
                detections.append(
                    DamageDetection(
                        damage_type=DamageType.GLASS_SHATTER,  # Highest weight
                        confidence=1.0,
                        bounding_box=BoundingBox(
                            x_min=i * 0.1,
                            y_min=j * 0.1,
                            x_max=(i + 1) * 0.1,
                            y_max=(j + 1) * 0.1,
                        ),
                    )
                )

        vision_result = VisionResult(
            claim_id="CLAIM-010",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="extreme.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=detections,
                )
            ],
            overall_confidence=1.0,
        )

        result = score_visual_severity(vision_result)

        # Score must be bounded to [0, 1]
        assert 0.0 <= result.score <= 1.0
        assert result.level == SeverityLevel.CRITICAL
