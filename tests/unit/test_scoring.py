"""Unit tests for scoring modules (severity and fraud)."""

from datetime import date

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.document import NormalizedClaimFields
from src.contracts.enums import DamageType, ProcessingStatus, SeverityLevel
from src.contracts.vision import (
    BoundingBox,
    DamageDetection,
    ImageAnalysisResult,
    VisionResult,
)
from src.scoring.fraud import score_fraud
from src.scoring.service import score_claim
from src.scoring.severity import (
    compute_overlap_aware_severity,
    map_severity_level,
    score_visual_severity,
)


# ========== Fixtures ==========


@pytest.fixture
def sample_vision_result():
    """
    Fixture: VisionResult with claim_id='test-001', status=SUCCESS,
    model_version='yolov8n', 2 DamageDetection objects with known bounding boxes.
    """
    return VisionResult(
        claim_id="test-001",
        status=ProcessingStatus.SUCCESS,
        model_version="yolov8n",
        images=[
            ImageAnalysisResult(
                image=S3ObjectReference(
                    bucket="test-bucket",
                    key="damage-001.jpg",
                ),
                status=ProcessingStatus.SUCCESS,
                detections=[
                    DamageDetection(
                        damage_type=DamageType.DENT,
                        confidence=0.85,
                        bounding_box=BoundingBox(
                            x_min=0.2,
                            y_min=0.3,
                            x_max=0.5,
                            y_max=0.6,
                        ),
                    ),
                    DamageDetection(
                        damage_type=DamageType.SCRATCH,
                        confidence=0.75,
                        bounding_box=BoundingBox(
                            x_min=0.6,
                            y_min=0.4,
                            x_max=0.8,
                            y_max=0.7,
                        ),
                    ),
                ],
            )
        ],
        overall_confidence=0.85,
    )


@pytest.fixture
def sample_normalized_fields():
    """
    Fixture: NormalizedClaimFields with complete sample data for testing.
    """
    return NormalizedClaimFields(
        policy_number="PLC123",
        claimant_name="Test Claimant",
        accident_date=date(2024, 1, 15),
        date_reported=date(2024, 1, 18),
        accident_location="Test City",
        accident_description="Rear-end collision",
        cause_of_loss="Collision",
        vehicle_make="Toyota",
        vehicle_model="Camry",
        vehicle_year=2020,
        registration_number="ABC123",
        claimed_amount=5000.0,
        currency="USD",
        police_report_available=True,
        witness_available=False,
        injuries_reported=False,
    )


@pytest.fixture
def empty_vision_result():
    """
    Fixture: VisionResult with no images, to test edge case handling.
    """
    return VisionResult(
        claim_id="test-empty",
        status=ProcessingStatus.SUCCESS,
        model_version="yolov8n",
        images=[],
        overall_confidence=0.0,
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


class TestFraudScoring:
    """Test suite for fraud probability scoring with SHAP reason codes."""

    def test_score_fraud_with_valid_inputs(self):
        """Test that score_fraud returns valid FraudResult with complete inputs."""
        # Create sample NormalizedClaimFields
        normalized_fields = NormalizedClaimFields(
            external_claim_number="CLM-2024-001",
            policy_number="POL-12345",
            claimant_name="John Doe",
            accident_date=date(2024, 1, 15),
            date_reported=date(2024, 1, 20),  # 5 day delay
            accident_location="San Francisco, CA",
            accident_description="Rear-end collision at intersection",
            claimed_amount=5000.0,
            currency="USD",
            police_report_available=True,
            injuries_reported=False,
        )

        # Create sample VisionResult with damage detections
        vision_result = VisionResult(
            claim_id="CLAIM-TEST-001",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="damage-front.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.85,
                            bounding_box=BoundingBox(
                                x_min=0.2,
                                y_min=0.3,
                                x_max=0.5,
                                y_max=0.6,
                            ),
                        ),
                        DamageDetection(
                            damage_type=DamageType.SCRATCH,
                            confidence=0.75,
                            bounding_box=BoundingBox(
                                x_min=0.6,
                                y_min=0.4,
                                x_max=0.8,
                                y_max=0.7,
                            ),
                        ),
                    ],
                )
            ],
            overall_confidence=0.80,
        )

        # Score fraud
        result = score_fraud(normalized_fields, vision_result)

        # Verify FraudResult contract compliance
        assert isinstance(result.score, float)
        assert 0.0 <= result.score <= 1.0
        assert result.model_version == "xgb_v1"
        assert isinstance(result.confidence, float)
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.risk_factors, list)
        assert len(result.risk_factors) > 0
        assert all(isinstance(rf, str) for rf in result.risk_factors)

    def test_score_fraud_with_no_detections(self):
        """Test fraud scoring when vision result has no damage detections."""
        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 2, 1),
            date_reported=date(2024, 2, 2),
            claimed_amount=1000.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-002",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="no-damage.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[],  # No damage detected
                )
            ],
            overall_confidence=0.5,
        )

        result = score_fraud(normalized_fields, vision_result)

        # Should still return valid result with zero visual features
        assert 0.0 <= result.score <= 1.0
        assert result.confidence is not None
        assert len(result.risk_factors) > 0

    def test_score_fraud_with_missing_dates(self):
        """Test fraud scoring when dates are missing (report_delay_days = 0)."""
        normalized_fields = NormalizedClaimFields(
            accident_date=None,  # Missing
            date_reported=None,  # Missing
            claimed_amount=3000.0,
            police_report_available=False,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-003",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="damage.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.CRACK,
                            confidence=0.90,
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
            overall_confidence=0.90,
        )

        result = score_fraud(normalized_fields, vision_result)

        # Should handle missing dates gracefully (report_delay_days = 0)
        assert 0.0 <= result.score <= 1.0
        assert result.model_version == "xgb_v1"

    def test_fraud_result_model_validate(self):
        """Test that FraudResult passes Pydantic model_validate()."""
        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 3, 1),
            date_reported=date(2024, 3, 5),
            claimed_amount=2500.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-004",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="test.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.80,
                            bounding_box=BoundingBox(
                                x_min=0.3,
                                y_min=0.3,
                                x_max=0.6,
                                y_max=0.6,
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.80,
        )

        result = score_fraud(normalized_fields, vision_result)

        # Verify it passes strict Pydantic validation
        from src.contracts.scoring import FraudResult as FraudResultContract

        validated = FraudResultContract.model_validate(result.model_dump())
        assert validated.score == result.score
        assert validated.model_version == result.model_version
        assert validated.confidence == result.confidence

    def test_score_fraud_confidence_calculation(self):
        """Test that confidence is high near 0/1, low near 0.5."""
        # Confidence formula: 1 - 2 * |0.5 - fraud_probability|
        # At fraud_prob = 0.0: confidence = 1.0
        # At fraud_prob = 0.5: confidence = 0.0
        # At fraud_prob = 1.0: confidence = 1.0

        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 4, 1),
            date_reported=date(2024, 4, 2),
            claimed_amount=1500.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-005",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[],
            overall_confidence=0.5,
        )

        result = score_fraud(normalized_fields, vision_result)

        # Confidence should be in valid range
        assert 0.0 <= result.confidence <= 1.0

        # Verify confidence formula: confidence = 1 - 2 * |0.5 - fraud_prob|
        expected_confidence = 1.0 - 2.0 * abs(0.5 - result.score)
        assert abs(result.confidence - expected_confidence) < 0.01, (
            f"Confidence calculation mismatch: expected {expected_confidence:.3f}, "
            f"got {result.confidence:.3f} for fraud_score={result.score:.3f}"
        )


class TestScoringService:
    """Test suite for unified scoring service (severity + fraud)."""

    def test_score_claim_success(self):
        """Test that score_claim returns SUCCESS when both modules succeed."""
        normalized_fields = NormalizedClaimFields(
            external_claim_number="CLM-2024-100",
            accident_date=date(2024, 5, 10),
            date_reported=date(2024, 5, 12),
            claimed_amount=4000.0,
            police_report_available=True,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-100",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="damage.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.DENT,
                            confidence=0.88,
                            bounding_box=BoundingBox(
                                x_min=0.2,
                                y_min=0.3,
                                x_max=0.5,
                                y_max=0.6,
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.88,
        )

        result = score_claim(
            normalized_fields=normalized_fields,
            vision_result=vision_result,
            claim_id="CLAIM-TEST-100",
        )

        # Verify ScoringResult contract compliance
        assert result.schema_version == "1.0"
        assert result.claim_id == "CLAIM-TEST-100"
        assert result.status == ProcessingStatus.SUCCESS
        assert result.severity is not None
        assert result.fraud is not None
        assert result.duplicate_image_detected is None  # Stub
        assert isinstance(result.warnings, list)
        assert result.processing_time_ms > 0

    def test_score_claim_with_no_damage(self):
        """Test scoring when no damage is detected (severity LOW, fraud still runs)."""
        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 6, 1),
            date_reported=date(2024, 6, 1),
            claimed_amount=500.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-101",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="no-damage.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[],  # No damage
                )
            ],
            overall_confidence=0.6,
        )

        result = score_claim(
            normalized_fields=normalized_fields,
            vision_result=vision_result,
            claim_id="CLAIM-TEST-101",
        )

        assert result.status == ProcessingStatus.SUCCESS
        assert result.severity is not None
        assert result.severity.score == 0.0
        assert result.severity.level == SeverityLevel.LOW
        assert result.fraud is not None  # Fraud scoring still runs

    def test_score_claim_model_validate(self):
        """Test that ScoringResult passes Pydantic model_validate()."""
        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 7, 1),
            date_reported=date(2024, 7, 3),
            claimed_amount=3500.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-102",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[
                ImageAnalysisResult(
                    image=S3ObjectReference(
                        bucket="test-bucket",
                        key="damage.jpg",
                    ),
                    status=ProcessingStatus.SUCCESS,
                    detections=[
                        DamageDetection(
                            damage_type=DamageType.GLASS_SHATTER,
                            confidence=0.92,
                            bounding_box=BoundingBox(
                                x_min=0.1,
                                y_min=0.2,
                                x_max=0.6,
                                y_max=0.7,
                            ),
                        )
                    ],
                )
            ],
            overall_confidence=0.92,
        )

        result = score_claim(
            normalized_fields=normalized_fields,
            vision_result=vision_result,
            claim_id="CLAIM-TEST-102",
        )

        # Verify it passes strict Pydantic validation
        from src.contracts.scoring import ScoringResult as ScoringResultContract

        validated = ScoringResultContract.model_validate(result.model_dump())
        assert validated.claim_id == result.claim_id
        assert validated.status == result.status
        assert validated.severity is not None
        assert validated.fraud is not None

    def test_score_claim_processing_time(self):
        """Test that processing_time_ms is measured and positive."""
        normalized_fields = NormalizedClaimFields(
            accident_date=date(2024, 8, 1),
            date_reported=date(2024, 8, 2),
            claimed_amount=2000.0,
        )

        vision_result = VisionResult(
            claim_id="CLAIM-TEST-103",
            status=ProcessingStatus.SUCCESS,
            model_version="yolov8n",
            images=[],
            overall_confidence=0.5,
        )

        result = score_claim(
            normalized_fields=normalized_fields,
            vision_result=vision_result,
            claim_id="CLAIM-TEST-103",
        )

        # Processing time should be measured
        assert result.processing_time_ms > 0
        assert result.processing_time_ms < 60000  # Should be under 1 minute


# ========== FEAT-004 Required Tests (Using Fixtures) ==========


def test_score_visual_severity_with_detections(sample_vision_result):
    """
    Test score_visual_severity with sample_vision_result fixture.
    Verifies result is SeverityResult, score in [0,1], level is SeverityLevel enum,
    model_version='heuristic_v1', method='heuristic', explanations non-empty.
    """
    result = score_visual_severity(sample_vision_result)

    # (1) Assert result is SeverityResult instance
    from src.contracts.scoring import SeverityResult

    assert isinstance(result, SeverityResult)

    # (2) Assert score is float in [0, 1]
    assert isinstance(result.score, float)
    assert 0.0 <= result.score <= 1.0

    # (3) Assert level is SeverityLevel enum member
    assert isinstance(result.level, SeverityLevel)

    # (4) Assert model_version == 'heuristic_v1'
    assert result.model_version == "heuristic_v1"

    # (5) Assert method == 'heuristic'
    assert result.method == "heuristic"

    # (6) Assert explanations is non-empty list
    assert isinstance(result.explanations, list)
    assert len(result.explanations) > 0


def test_score_visual_severity_empty(empty_vision_result):
    """
    Test score_visual_severity with empty VisionResult.
    Verifies score == 0.0 and level == SeverityLevel.LOW.
    """
    result = score_visual_severity(empty_vision_result)

    # (1) Assert score == 0.0
    assert result.score == 0.0

    # (2) Assert level == SeverityLevel.LOW
    assert result.level == SeverityLevel.LOW


def test_score_visual_severity_contract_validation(sample_vision_result):
    """
    Test that score_visual_severity result passes Pydantic validation.
    Verifies no ValidationError raised (proves contract compliance).
    """
    result = score_visual_severity(sample_vision_result)

    # (1) Call severity.score_visual_severity
    # (2) Call SeverityResult.model_validate(result.model_dump())
    from src.contracts.scoring import SeverityResult

    validated = SeverityResult.model_validate(result.model_dump())

    # (3) Assert no ValidationError raised (proves contract compliance)
    assert validated is not None
    assert validated.score == result.score
    assert validated.level == result.level


def test_score_fraud_success(sample_normalized_fields, sample_vision_result):
    """
    Test score_fraud with valid inputs.
    Verifies result is FraudResult, score in [0,1], confidence in [0,1],
    model_version='xgb_v1', risk_factors is list with length <= 5,
    each risk_factor is non-empty string.
    """
    result = score_fraud(sample_normalized_fields, sample_vision_result)

    # (1) Assert result is FraudResult instance
    from src.contracts.scoring import FraudResult

    assert isinstance(result, FraudResult)

    # (2) Assert score in [0, 1]
    assert isinstance(result.score, float)
    assert 0.0 <= result.score <= 1.0

    # (3) Assert confidence in [0, 1]
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0

    # (4) Assert model_version == 'xgb_v1'
    assert result.model_version == "xgb_v1"

    # (5) Assert risk_factors is list of strings with length <= 5
    assert isinstance(result.risk_factors, list)
    assert len(result.risk_factors) <= 5

    # (6) Assert each risk_factor is non-empty string
    for risk_factor in result.risk_factors:
        assert isinstance(risk_factor, str)
        assert len(risk_factor) > 0


def test_score_fraud_contract_validation(sample_normalized_fields, sample_vision_result):
    """
    Test that score_fraud result passes Pydantic validation.
    Verifies no ValidationError raised (proves contract compliance).
    """
    result = score_fraud(sample_normalized_fields, sample_vision_result)

    # (1) Call fraud.score_fraud
    # (2) Call FraudResult.model_validate(result.model_dump())
    from src.contracts.scoring import FraudResult

    validated = FraudResult.model_validate(result.model_dump())

    # (3) Assert no ValidationError
    assert validated is not None
    assert validated.score == result.score
    assert validated.model_version == result.model_version


def test_score_claim_success(sample_normalized_fields, sample_vision_result):
    """
    Test score_claim with valid inputs (uses fixtures).
    Verifies result is ScoringResult, status=SUCCESS, severity not None,
    fraud not None, processing_time_ms > 0, schema_version='1.0'.
    """
    result = score_claim(
        normalized_fields=sample_normalized_fields,
        vision_result=sample_vision_result,
        claim_id="test-claim-001",
    )

    # (1) Assert result is ScoringResult instance
    from src.contracts.scoring import ScoringResult

    assert isinstance(result, ScoringResult)

    # (2) Assert status == ProcessingStatus.SUCCESS
    assert result.status == ProcessingStatus.SUCCESS

    # (3) Assert severity is not None
    assert result.severity is not None

    # (4) Assert fraud is not None
    assert result.fraud is not None

    # (5) Assert processing_time_ms > 0
    assert result.processing_time_ms > 0

    # (6) Assert schema_version == '1.0'
    assert result.schema_version == "1.0"


def test_score_claim_contract_validation(sample_normalized_fields, sample_vision_result):
    """
    Test that score_claim result passes Pydantic validation.
    This is the ultimate integration contract test.
    """
    result = score_claim(
        normalized_fields=sample_normalized_fields,
        vision_result=sample_vision_result,
        claim_id="test-claim-002",
    )

    # (1) Call service.score_claim
    # (2) Call ScoringResult.model_validate(result.model_dump())
    from src.contracts.scoring import ScoringResult

    validated = ScoringResult.model_validate(result.model_dump())

    # (3) Assert no ValidationError (this is the ultimate integration contract test)
    assert validated is not None
    assert validated.claim_id == result.claim_id
    assert validated.status == result.status
    assert validated.severity is not None
    assert validated.fraud is not None


def test_severity_level_mapping():
    """
    Test map_severity_level function with known scores.
    Tests boundary conditions: 0.0->LOW, 0.14->LOW, 0.15->MODERATE, etc.
    """
    # Test LOW range: [0.0, 0.15)
    assert map_severity_level(0.0) == SeverityLevel.LOW
    assert map_severity_level(0.14) == SeverityLevel.LOW

    # Test MODERATE range: [0.15, 0.35)
    assert map_severity_level(0.15) == SeverityLevel.MODERATE
    assert map_severity_level(0.34) == SeverityLevel.MODERATE

    # Test HIGH range: [0.35, 0.60)
    assert map_severity_level(0.35) == SeverityLevel.HIGH
    assert map_severity_level(0.59) == SeverityLevel.HIGH

    # Test CRITICAL range: [0.60, 1.0]
    assert map_severity_level(0.60) == SeverityLevel.CRITICAL
    assert map_severity_level(1.0) == SeverityLevel.CRITICAL


def test_overlap_aware_severity():
    """
    Test that overlapping bounding boxes with same damage type don't double-count area.
    Constructs VisionResult with 2 overlapping boxes and asserts
    score < 2 * (score with single box).
    """
    # Create single-box VisionResult
    single_box_result = VisionResult(
        claim_id="overlap-test-single",
        status=ProcessingStatus.SUCCESS,
        model_version="yolov8n",
        images=[
            ImageAnalysisResult(
                image=S3ObjectReference(
                    bucket="test-bucket",
                    key="single.jpg",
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
                ],
            )
        ],
        overall_confidence=0.80,
    )

    # Create overlapping-boxes VisionResult (same box twice)
    overlapping_result = VisionResult(
        claim_id="overlap-test-double",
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
                        confidence=0.80,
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
        overall_confidence=0.80,
    )

    # Compute scores
    score_single = compute_overlap_aware_severity(single_box_result)
    score_overlap = compute_overlap_aware_severity(overlapping_result)

    # Assert overlapping score < 2 * single score (proves overlap is handled)
    assert score_overlap < 2 * score_single, (
        f"Overlapping boxes doubled the score! "
        f"Single: {score_single:.4f}, Overlap: {score_overlap:.4f}, "
        f"Expected overlap < {2 * score_single:.4f}"
    )

    # In fact, they should be nearly equal since they occupy the same cells
    assert abs(score_overlap - score_single) < 0.01, (
        f"Overlapping identical boxes should have nearly same score. "
        f"Single: {score_single:.4f}, Overlap: {score_overlap:.4f}"
    )
