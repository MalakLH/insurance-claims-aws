"""
Unit tests for Vision Inference Module.

Tests cover:
- Model loading and fallback behavior
- Damage detection with mocked YOLO results
- Bounding box normalization and degenerate filtering
- FastAPI /ping and /invocations endpoints
- S3 URI parsing
- Contract compliance
"""

import os
from unittest.mock import MagicMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.contracts.enums import DamageType, ProcessingStatus
from src.contracts.vision import BoundingBox, VisionResult
from src.vision.detector import (
    CLASS_ID_TO_DAMAGE_TYPE,
    DEFAULT_WEIGHTS,
    DamageDetector,
    detect_damage,
    load_model,
    parse_s3_uri,
)
from src.vision.serve import app


# Test fixtures
@pytest.fixture
def test_client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_yolo_result():
    """Create a mock YOLO result object."""

    def _create_result(boxes_data: list[tuple[int, float, list[float]]]):
        """
        Create mock YOLO result.

        Args:
            boxes_data: List of (class_id, confidence, [x1, y1, x2, y2]) tuples
        """
        result = Mock()
        result.orig_shape = (480, 640)  # height, width

        boxes = []
        for cls_id, conf, xyxy in boxes_data:
            box = Mock()
            box.cls = Mock()
            box.cls.item = Mock(return_value=cls_id)
            box.conf = Mock()
            box.conf.item = Mock(return_value=conf)
            box.xyxy = [[xyxy[0], xyxy[1], xyxy[2], xyxy[3]]]
            boxes.append(box)

        result.boxes = boxes if boxes else None
        return [result]

    return _create_result


# Model loading tests
def test_load_model_fallback_when_missing():
    """Test that load_model returns None when weights file is missing."""
    model = load_model("nonexistent/path/weights.pt")
    assert model is None


def test_detect_damage_fallback_when_no_model():
    """Test detect_damage returns FAILED status when model is None."""
    result = detect_damage(
        claim_id="test-001",
        image_sources=[b"fake image bytes"],
        model=None,
    )

    assert isinstance(result, VisionResult)
    assert result.status == ProcessingStatus.FAILED
    assert result.claim_id == "test-001"
    assert "Model weights not found" in result.warnings
    assert len(result.images) == 0


# Class mapping tests
def test_class_id_to_damage_type_mapping():
    """Test that all 6 YOLO class IDs map correctly to DamageType enums."""
    assert CLASS_ID_TO_DAMAGE_TYPE[0] == DamageType.DENT
    assert CLASS_ID_TO_DAMAGE_TYPE[1] == DamageType.SCRATCH
    assert CLASS_ID_TO_DAMAGE_TYPE[2] == DamageType.CRACK
    assert CLASS_ID_TO_DAMAGE_TYPE[3] == DamageType.GLASS_SHATTER
    assert CLASS_ID_TO_DAMAGE_TYPE[4] == DamageType.LAMP_BROKEN
    assert CLASS_ID_TO_DAMAGE_TYPE[5] == DamageType.TIRE_FLAT
    assert len(CLASS_ID_TO_DAMAGE_TYPE) == 6


# Bounding box tests
def test_bounding_box_normalization(mock_yolo_result):
    """Test that pixel coordinates are normalized to [0, 1]."""
    # Create mock YOLO model
    mock_model = Mock()
    mock_model.predict = Mock(
        return_value=mock_yolo_result(
            [
                (0, 0.95, [100.0, 150.0, 200.0, 300.0])  # dent at pixel coords
            ]
        )
    )

    result = detect_damage(
        claim_id="test-002",
        image_sources=["fake_path.jpg"],
        model=mock_model,
    )

    assert len(result.images) == 1
    assert len(result.images[0].detections) == 1

    detection = result.images[0].detections[0]
    bbox = detection.bounding_box

    # Image dimensions: 640w x 480h
    # Expected normalized: x_min=100/640, y_min=150/480, x_max=200/640, y_max=300/480
    assert pytest.approx(bbox.x_min, abs=0.001) == 100.0 / 640.0
    assert pytest.approx(bbox.y_min, abs=0.001) == 150.0 / 480.0
    assert pytest.approx(bbox.x_max, abs=0.001) == 200.0 / 640.0
    assert pytest.approx(bbox.y_max, abs=0.001) == 300.0 / 480.0

    # All coordinates should be in [0, 1]
    assert 0.0 <= bbox.x_min <= 1.0
    assert 0.0 <= bbox.y_min <= 1.0
    assert 0.0 <= bbox.x_max <= 1.0
    assert 0.0 <= bbox.y_max <= 1.0


def test_degenerate_box_filtered(mock_yolo_result):
    """Test that degenerate bounding boxes (x_min >= x_max) are filtered out."""
    mock_model = Mock()
    mock_model.predict = Mock(
        return_value=mock_yolo_result(
            [
                (0, 0.90, [200.0, 150.0, 200.0, 300.0]),  # x_min == x_max
                (1, 0.85, [100.0, 300.0, 200.0, 300.0]),  # y_min == y_max
                (2, 0.80, [300.0, 150.0, 200.0, 300.0]),  # x_min > x_max
            ]
        )
    )

    result = detect_damage(
        claim_id="test-003",
        image_sources=["fake_path.jpg"],
        model=mock_model,
    )

    # All boxes should be filtered out
    assert len(result.images) == 1
    assert len(result.images[0].detections) == 0


# Contract compliance tests
def test_vision_result_contract_compliance():
    """Test that VisionResult can be serialized and validated."""
    # Create a minimal VisionResult
    result = VisionResult(
        claim_id="test-004",
        status=ProcessingStatus.SUCCESS,
        model_version="yolo_cardd_v1",
        images=[],
        processing_time_ms=123,
    )

    # Serialize and validate
    dumped = result.model_dump()
    validated = VisionResult.model_validate(dumped)

    assert validated.claim_id == "test-004"
    assert validated.status == ProcessingStatus.SUCCESS
    assert validated.model_version == "yolo_cardd_v1"
    assert validated.processing_time_ms == 123


# S3 URI parsing tests
def test_parse_s3_uri():
    """Test S3 URI parsing into bucket and key."""
    bucket, key = parse_s3_uri("s3://my-bucket/path/to/image.jpg")
    assert bucket == "my-bucket"
    assert key == "path/to/image.jpg"

    # Test nested paths
    bucket, key = parse_s3_uri("s3://another-bucket/deeply/nested/path/file.png")
    assert bucket == "another-bucket"
    assert key == "deeply/nested/path/file.png"


def test_parse_s3_uri_invalid():
    """Test that invalid S3 URIs raise ValueError."""
    with pytest.raises(ValueError, match="Invalid S3 URI"):
        parse_s3_uri("http://bucket/key")

    with pytest.raises(ValueError, match="Invalid S3 URI"):
        parse_s3_uri("s3://bucket-only")

    with pytest.raises(ValueError, match="Invalid S3 URI"):
        parse_s3_uri("s3:///missing-bucket/key")


# FastAPI endpoint tests
def test_ping_healthy(test_client):
    """Test /ping endpoint returns 200 when model is loaded."""
    with patch("src.vision.serve._detector") as mock_detector:
        mock_detector.is_loaded = True

        response = test_client.get("/ping")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_version"] == "yolo_cardd_v1"


def test_ping_unhealthy(test_client):
    """Test /ping endpoint returns 503 when model is not loaded."""
    with patch("src.vision.serve._detector", None):
        response = test_client.get("/ping")
        assert response.status_code == 503


def test_invocations_raw_image_bytes(test_client):
    """Test /invocations with raw image bytes."""
    fake_result = VisionResult(
        claim_id="test-005",
        status=ProcessingStatus.SUCCESS,
        model_version="yolo_cardd_v1",
        images=[],
        processing_time_ms=50,
    )

    with patch("src.vision.serve._detector") as mock_detector:
        mock_detector.detect = Mock(return_value=fake_result)

        response = test_client.post(
            "/invocations",
            content=b"fake jpeg bytes",
            headers={
                "Content-Type": "image/jpeg",
                "X-Claim-Id": "test-005",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["claim_id"] == "test-005"
        assert data["status"] == "success"
        mock_detector.detect.assert_called_once()


def test_invocations_json_payload(test_client):
    """Test /invocations with JSON payload containing S3 URIs."""
    fake_result = VisionResult(
        claim_id="test-006",
        status=ProcessingStatus.SUCCESS,
        model_version="yolo_cardd_v1",
        images=[],
        processing_time_ms=75,
    )

    with patch("src.vision.serve._detector") as mock_detector:
        mock_detector.detect = Mock(return_value=fake_result)

        payload = {
            "claim_id": "test-006",
            "image_uris": [
                "s3://my-bucket/image1.jpg",
                "s3://my-bucket/image2.jpg",
            ],
        }

        response = test_client.post(
            "/invocations",
            json=payload,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["claim_id"] == "test-006"
        assert data["status"] == "success"

        # Verify detector was called with correct arguments
        call_args = mock_detector.detect.call_args
        assert call_args[1]["claim_id"] == "test-006"
        assert call_args[1]["image_sources"] == payload["image_uris"]


# DamageDetector class tests
def test_damage_detector_is_loaded():
    """Test DamageDetector.is_loaded property."""
    with patch("src.vision.detector.load_model") as mock_load:
        # Test when model loads successfully
        mock_load.return_value = Mock()
        detector = DamageDetector()
        assert detector.is_loaded is True

        # Test when model fails to load
        mock_load.return_value = None
        detector = DamageDetector()
        assert detector.is_loaded is False


def test_damage_detector_detect():
    """Test DamageDetector.detect method."""
    with patch("src.vision.detector.load_model") as mock_load:
        mock_model = Mock()
        mock_load.return_value = mock_model

        # Mock the detect_damage function
        with patch("src.vision.detector.detect_damage") as mock_detect:
            fake_result = VisionResult(
                claim_id="test-007",
                status=ProcessingStatus.SUCCESS,
                model_version="yolo_cardd_v1",
                images=[],
                processing_time_ms=100,
            )
            mock_detect.return_value = fake_result

            detector = DamageDetector()
            result = detector.detect("test-007", ["image.jpg"])

            assert result.claim_id == "test-007"
            mock_detect.assert_called_once_with(
                "test-007", ["image.jpg"], mock_model
            )


def test_synthetic_s3_reference_warning_for_bytes():
    """Test that raw bytes input generates synthetic S3 reference warning."""
    with patch("src.vision.detector.load_model") as mock_load:
        mock_model = Mock()
        mock_model.predict.return_value = [
            Mock(orig_shape=(100, 100), boxes=None)
        ]
        mock_load.return_value = mock_model

        result = detect_damage(
            claim_id="test-bytes-001",
            image_sources=[b"fake_jpeg_data"],
            model=mock_model,
        )

        assert result.status == ProcessingStatus.SUCCESS
        assert len(result.images) == 1
        assert result.images[0].image.bucket == "local"
        assert result.images[0].image.key == "bytes_test-bytes-001_0"
        assert any(
            "synthetic" in warning.lower()
            for warning in result.images[0].warnings
        )


def test_synthetic_s3_reference_warning_for_local_file():
    """Test that local file paths generate synthetic S3 reference warning."""
    with patch("src.vision.detector.load_model") as mock_load:
        with patch("pathlib.Path.resolve") as mock_resolve:
            mock_resolve.return_value = "C:\\absolute\\path\\test.jpg"
            mock_model = Mock()
            mock_model.predict.return_value = [
                Mock(orig_shape=(100, 100), boxes=None)
            ]
            mock_load.return_value = mock_model

            result = detect_damage(
                claim_id="test-local-001",
                image_sources=["test.jpg"],
                model=mock_model,
            )

            assert result.status == ProcessingStatus.SUCCESS
            assert len(result.images) == 1
            assert result.images[0].image.bucket == "local"
            assert any(
                "synthetic" in warning.lower()
                for warning in result.images[0].warnings
            )


def test_temp_file_cleanup_on_error():
    """Test that temp files are cleaned up even when processing fails."""
    import tempfile
    
    with patch("src.vision.detector.load_model") as mock_load:
        mock_model = Mock()
        # Mock predict to raise an exception
        mock_model.predict.side_effect = RuntimeError("YOLO inference failed")
        mock_load.return_value = mock_model

        created_files = []
        original_tempfile = tempfile.NamedTemporaryFile
        
        def track_tempfile(*args, **kwargs):
            temp = original_tempfile(*args, **kwargs)
            created_files.append(temp.name)
            return temp
        
        with patch("tempfile.NamedTemporaryFile", side_effect=track_tempfile):
            result = detect_damage(
                claim_id="test-cleanup",
                image_sources=[b"fake_jpeg_data"],
                model=mock_model,
            )

            # Verify result shows failure
            assert result.status == ProcessingStatus.FAILED
            assert len(result.images) == 1
            assert result.images[0].status == ProcessingStatus.FAILED
            
            # Verify temp file was cleaned up
            for temp_path in created_files:
                assert not os.path.exists(temp_path), f"Temp file leaked: {temp_path}"


def test_bounding_box_area_property():
    """
    Test that BoundingBox.area property computes correctly.
    
    The area property is available for future filtering/weighting logic
    (e.g., filtering tiny boxes, weighting severity by damaged area).
    """
    bbox = BoundingBox(x_min=0.2, y_min=0.3, x_max=0.7, y_max=0.8)
    expected_area = (0.7 - 0.2) * (0.8 - 0.3)
    assert abs(bbox.area - expected_area) < 1e-6


def test_s3_download_and_temp_file_cleanup():
    """Test that S3 URIs download correctly and temp files are cleaned up."""
    import tempfile
    
    with patch("src.vision.detector.load_model") as mock_load:
        mock_model = Mock()
        mock_model.predict.return_value = [
            Mock(orig_shape=(100, 100), boxes=None)
        ]
        mock_load.return_value = mock_model
        
        created_files = []
        original_tempfile = tempfile.NamedTemporaryFile
        
        def track_tempfile(*args, **kwargs):
            temp = original_tempfile(*args, **kwargs)
            created_files.append(temp.name)
            return temp
        
        # Mock download_s3_image to return fake bytes
        fake_image_bytes = b"fake_s3_jpeg_data"
        with patch("src.vision.detector.download_s3_image", return_value=fake_image_bytes) as mock_download:
            with patch("tempfile.NamedTemporaryFile", side_effect=track_tempfile):
                result = detect_damage(
                    claim_id="test-s3-001",
                    image_sources=["s3://my-bucket/test/image.jpg"],
                    model=mock_model,
                )
                
                # Verify S3 download was called
                mock_download.assert_called_once_with("s3://my-bucket/test/image.jpg")
                
                # Verify result
                assert result.status == ProcessingStatus.SUCCESS
                assert len(result.images) == 1
                assert result.images[0].image.bucket == "my-bucket"
                assert result.images[0].image.key == "test/image.jpg"
                
                # Verify temp file was cleaned up
                for temp_path in created_files:
                    assert not os.path.exists(temp_path), f"Temp file leaked: {temp_path}"


def test_empty_image_sources_list():
    """Test that empty image_sources list returns SUCCESS with warning."""
    with patch("src.vision.detector.load_model") as mock_load:
        mock_model = Mock()
        mock_load.return_value = mock_model

        result = detect_damage(
            claim_id="test-empty-001",
            image_sources=[],
            model=mock_model,
        )

        assert result.status == ProcessingStatus.SUCCESS
        assert len(result.images) == 0
        assert result.overall_confidence is None
        assert "No images provided for processing" in result.warnings
        assert result.processing_time_ms >= 0


# Smoke test (skipped by default)
@pytest.mark.skipif(
    os.environ.get("RUN_SMOKE_TEST") != "1",
    reason="Smoke test only runs when RUN_SMOKE_TEST=1",
)
def test_smoke_real_inference():
    """
    Smoke test with real model weights and image.

    Set RUN_SMOKE_TEST=1 to enable this test.
    """
    # Check if weights exist
    if not os.path.exists(DEFAULT_WEIGHTS):
        pytest.skip(f"Model weights not found at {DEFAULT_WEIGHTS}")

    # Try to find a test image
    test_image_dir = "data/processed/yolo/images/test"
    if not os.path.exists(test_image_dir):
        pytest.skip(f"Test image directory not found: {test_image_dir}")

    # Find first .jpg file
    import glob

    jpg_files = glob.glob(os.path.join(test_image_dir, "*.jpg"))
    if not jpg_files:
        pytest.skip("No test images found")

    test_image = jpg_files[0]

    # Load model and run inference
    model = load_model(DEFAULT_WEIGHTS)
    assert model is not None, "Failed to load model"

    result = detect_damage(
        claim_id="smoke-test",
        image_sources=[test_image],
        model=model,
    )

    # Verify result structure
    assert isinstance(result, VisionResult)
    assert result.claim_id == "smoke-test"
    assert result.model_version == "yolo_cardd_v1"
    assert result.processing_time_ms > 0
    assert len(result.images) == 1

    print(f"\n=== Smoke Test Result ===")
    print(f"Status: {result.status}")
    print(f"Processing time: {result.processing_time_ms}ms")
    print(f"Detections: {len(result.images[0].detections)}")
    if result.overall_confidence:
        print(f"Confidence: {result.overall_confidence:.3f}")
