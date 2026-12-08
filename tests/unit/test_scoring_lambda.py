"""
Unit tests for AWS Lambda scoring handler.

Tests cover:
- Step Functions and API Gateway payload formats
- Input validation and error handling
- Fraud scoring integration with SHAP
- Model caching behavior
- Partial failure scenarios
"""

import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.scoring import lambda_handler


@pytest.fixture
def mock_fraud_model():
    """Mock fraud model artifacts for testing without real .joblib files."""
    mock_pipeline = Mock()
    mock_pipeline.predict_proba.return_value = np.array([[0.7, 0.3]])  # 30% fraud

    mock_booster = Mock()

    mock_metadata = {
        "model_version": "xgb_v1",
        "shap_summary": {
            "reason_code_templates": {
                "report_delay_days": "High report delay (+{contribution:.2f})",
                "severity_damage_mismatch": "Damage mismatch (+{contribution:.2f})",
            }
        },
    }

    return (mock_pipeline, mock_booster, mock_metadata)


@pytest.fixture
def sample_step_functions_event():
    """Realistic Step Functions payload matching contract schemas."""
    return {
        "claim": {
            "external_claim_number": "TEST-001",
            "accident_date": "2024-01-15",
            "date_reported": "2024-01-20",
            "accident_location": "Los Angeles, CA",
            "claimed_amount": 5000.0,
            "police_report_available": True,
            "injuries_reported": False,
        },
        "vision_result": {
            "claim_id": "TEST-001",
            "status": "success",
            "model_version": "yolo_cardd_v1",
            "images": [
                {
                    "image": {"bucket": "test-bucket", "key": "damage.jpg"},
                    "status": "success",
                    "detections": [
                        {
                            "damage_type": "dent",
                            "confidence": 0.85,
                            "bounding_box": {
                                "x_min": 0.2,
                                "y_min": 0.3,
                                "x_max": 0.5,
                                "y_max": 0.6,
                            },
                        }
                    ],
                    "warnings": [],
                }
            ],
            "overall_confidence": 0.85,
            "warnings": [],
            "raw_result": None,
            "processing_time_ms": 150,
        },
    }


@pytest.fixture
def sample_api_gateway_event(sample_step_functions_event):
    """API Gateway event wrapping Step Functions payload in body."""
    return {"body": json.dumps(sample_step_functions_event)}


def test_handler_step_functions_payload(sample_step_functions_event, mock_fraud_model):
    """Test handler with Step Functions direct JSON payload."""
    with patch("src.scoring.fraud.load_fraud_model", return_value=mock_fraud_model):
        response = lambda_handler.handler(sample_step_functions_event, {})

    assert response["statusCode"] == 200

    result = json.loads(response["body"])

    # Validate contract compliance
    assert result["status"] in ["success", "partial", "failed"]
    assert result["claim_id"] == "TEST-001"
    assert "severity" in result
    assert "fraud" in result

    # Check severity result
    assert result["severity"]["level"] in ["low", "moderate", "high", "critical"]
    assert 0.0 <= result["severity"]["score"] <= 1.0

    # Check fraud result
    assert 0.0 <= result["fraud"]["score"] <= 1.0
    assert result["fraud"]["model_version"] == "xgb_v1"

    # Verify processing time is recorded
    assert result["processing_time_ms"] > 0


def test_handler_api_gateway_payload(sample_api_gateway_event, mock_fraud_model):
    """Test handler with API Gateway event wrapping payload."""
    with patch("src.scoring.fraud.load_fraud_model", return_value=mock_fraud_model):
        response = lambda_handler.handler(sample_api_gateway_event, {})

    assert response["statusCode"] == 200

    result = json.loads(response["body"])

    assert result["status"] in ["success", "partial", "failed"]
    assert result["claim_id"] == "TEST-001"


def test_handler_missing_claim_key():
    """Test handler with missing 'claim' key returns 400."""
    event = {
        "vision_result": {
            "claim_id": "TEST-001",
            "status": "success",
            "images": [],
            "overall_confidence": 0.0,
            "warnings": [],
            "raw_result": None,
            "processing_time_ms": 0,
        }
    }

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error
    assert "claim" in error["error"].lower()


def test_handler_missing_vision_result_key():
    """Test handler with missing 'vision_result' key returns 400."""
    event = {
        "claim": {
            "external_claim_number": "TEST-001",
            "claimed_amount": 5000.0,
        }
    }

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error
    assert "vision_result" in error["error"].lower()


def test_handler_invalid_vision_result_schema():
    """Test handler with invalid vision_result schema returns 400."""
    event = {
        "claim": {
            "external_claim_number": "TEST-001",
            "claimed_amount": 5000.0,
        },
        "vision_result": {
            "invalid": "schema",  # Missing required fields
        },
    }

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error
    assert "vision_result" in error.get("field", "")


def test_handler_invalid_claim_schema():
    """Test handler with invalid claim schema returns 400."""
    event = {
        "claim": {
            "claimed_amount": "not_a_number",  # Invalid type
        },
        "vision_result": {
            "claim_id": "TEST-001",
            "status": "success",
            "images": [],
            "overall_confidence": 0.0,
            "warnings": [],
            "raw_result": None,
            "processing_time_ms": 0,
        },
    }

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error


def test_handler_fraud_scoring_failure(sample_step_functions_event):
    """Test handler when fraud scoring raises exception returns PARTIAL status (graceful degradation)."""
    with patch(
        "src.scoring.fraud.score_fraud", side_effect=RuntimeError("Model inference failed")
    ):
        response = lambda_handler.handler(sample_step_functions_event, {})

    # Scoring service handles fraud failures gracefully with PARTIAL status
    assert response["statusCode"] == 200

    result = json.loads(response["body"])
    assert result["status"] == "partial"
    assert result["severity"] is not None  # Severity should still work
    assert result["fraud"] is None  # Fraud failed
    assert len(result["warnings"]) > 0  # Should have warning about fraud failure


def test_handler_empty_vision_results(mock_fraud_model):
    """Test handler with empty vision results (no detections) still succeeds."""
    event = {
        "claim": {
            "external_claim_number": "TEST-002",
            "accident_date": "2024-01-15",
            "claimed_amount": 5000.0,
        },
        "vision_result": {
            "claim_id": "TEST-002",
            "status": "success",
            "model_version": "yolo_cardd_v1",
            "images": [],  # No images
            "overall_confidence": 0.0,
            "warnings": ["No damage detected"],
            "raw_result": None,
            "processing_time_ms": 100,
        },
    }

    with patch("src.scoring.fraud.load_fraud_model", return_value=mock_fraud_model):
        response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 200

    result = json.loads(response["body"])

    # Severity should be LOW with no detections
    assert result["severity"]["level"] == "low"
    assert result["severity"]["score"] == 0.0

    # Fraud scoring should still run
    assert "fraud" in result
    assert 0.0 <= result["fraud"]["score"] <= 1.0


def test_handler_high_fraud_mismatch_shap_codes(mock_fraud_model):
    """Test handler returns SHAP reason codes for high-fraud claims."""
    event = {
        "claim": {
            "external_claim_number": "FRAUD-001",
            "accident_date": "2024-01-01",
            "date_reported": "2024-02-15",  # 45 days delay
            "claimed_amount": 50000.0,  # High claim
            "police_report_available": False,
        },
        "vision_result": {
            "claim_id": "FRAUD-001",
            "status": "success",
            "model_version": "yolo_cardd_v1",
            "images": [
                {
                    "image": {"bucket": "test", "key": "minor.jpg"},
                    "status": "success",
                    "detections": [
                        {
                            "damage_type": "scratch",  # Minor damage
                            "confidence": 0.6,
                            "bounding_box": {
                                "x_min": 0.1,
                                "y_min": 0.1,
                                "x_max": 0.2,
                                "y_max": 0.2,
                            },
                        }
                    ],
                    "warnings": [],
                }
            ],
            "overall_confidence": 0.6,
            "warnings": [],
            "raw_result": None,
            "processing_time_ms": 120,
        },
    }

    with patch("src.scoring.fraud.load_fraud_model", return_value=mock_fraud_model):
        response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 200

    result = json.loads(response["body"])

    # Check SHAP reason codes are present
    assert "fraud" in result
    assert "risk_factors" in result["fraud"]
    assert len(result["fraud"]["risk_factors"]) > 0


def test_handler_api_gateway_invalid_json():
    """Test handler with API Gateway event containing invalid JSON returns 400."""
    event = {"body": "{invalid json}"}

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error
    assert "json" in error["error"].lower()


def test_handler_malformed_event_structure():
    """Test handler with completely malformed event structure returns 400."""
    event = {"unexpected": "structure"}

    response = lambda_handler.handler(event, {})

    assert response["statusCode"] == 400

    error = json.loads(response["body"])
    assert "error" in error
    assert "event structure" in error["error"].lower()
