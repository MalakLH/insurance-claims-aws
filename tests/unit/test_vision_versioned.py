"""Regression tests for version-aware vision integration."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.contracts.common import S3ObjectReference
from src.contracts.enums import ProcessingStatus
from src.vision import serve
from src.vision.detector import detect_damage, download_s3_image


@pytest.fixture
def reference():
    return S3ObjectReference(
        bucket="test-bucket",
        key="claims/CLM-TEST/images/damage_01.jpg",
        version_id="version-001",
    )


@pytest.fixture
def model():
    model = Mock()
    model.predict.return_value = [Mock(orig_shape=(100, 100), boxes=None)]
    return model


def test_download_requests_exact_version(reference):
    body = BytesIO(b"image bytes")
    with patch("boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": body}
        assert download_s3_image(reference.uri, reference.version_id) == b"image bytes"
        client.return_value.get_object.assert_called_once_with(
            Bucket=reference.bucket, Key=reference.key, VersionId=reference.version_id
        )
    assert body.closed


def test_versioned_detection_preserves_reference(reference, model):
    with patch("src.vision.detector.download_s3_image", return_value=b"image") as download:
        result = detect_damage("CLM-TEST", [reference], model)
    download.assert_called_once_with(reference.uri, version_id=reference.version_id)
    assert result.status == ProcessingStatus.SUCCESS
    assert result.images[0].image == reference
    assert not result.images[0].warnings
    assert not Path(model.predict.call_args.kwargs["source"]).exists()


def test_failed_download_preserves_reference(reference, model):
    with patch("src.vision.detector.download_s3_image", side_effect=RuntimeError("missing version")):
        result = detect_damage("CLM-TEST", [reference], model)
    assert result.status == ProcessingStatus.FAILED
    assert result.images[0].image == reference
    assert result.images[0].status == ProcessingStatus.FAILED
    model.predict.assert_not_called()


def test_missing_version_does_not_download(reference, model):
    reference.version_id = None
    with patch("src.vision.detector.download_s3_image") as download:
        result = detect_damage("CLM-TEST", [reference], model)
    assert result.status == ProcessingStatus.FAILED
    download.assert_not_called()


def test_partial_processing(reference, model):
    other = reference.model_copy(update={"key": "other.jpg"})
    with patch("src.vision.detector.download_s3_image", side_effect=[b"image", RuntimeError("missing")]):
        result = detect_damage("CLM-TEST", [reference, other], model)
    assert result.status == ProcessingStatus.PARTIAL
    assert [item.image for item in result.images] == [reference, other]


def test_http_versioned_request(reference, model, monkeypatch):
    detector = Mock()
    detector.detect.side_effect = lambda claim_id, image_sources: detect_damage(claim_id, image_sources, model)
    monkeypatch.setattr(serve, "_detector", detector)
    with patch("src.vision.detector.download_s3_image", return_value=b"image"):
        response = TestClient(serve.app).post("/invocations", json={
            "claim_id": "CLM-TEST", "images": [reference.model_dump()]
        })
    assert response.status_code == 200
    assert response.json()["images"][0]["image"] == reference.model_dump()
    detector.detect.assert_called_once_with(claim_id="CLM-TEST", image_sources=[reference])


@pytest.mark.parametrize("version", [None, "", "null", " "])
def test_http_rejects_invalid_version(reference, monkeypatch, version):
    detector = Mock()
    monkeypatch.setattr(serve, "_detector", detector)
    image = reference.model_dump()
    image["version_id"] = version
    response = TestClient(serve.app).post("/invocations", json={
        "claim_id": "CLM-TEST", "images": [image]
    })
    assert response.status_code == 400
    detector.detect.assert_not_called()


def test_http_rejects_malformed_json(monkeypatch):
    detector = Mock()
    monkeypatch.setattr(serve, "_detector", detector)
    response = TestClient(serve.app).post("/invocations", content=b"{", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    detector.detect.assert_not_called()
