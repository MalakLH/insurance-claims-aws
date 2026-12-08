
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.contracts.common import S3ObjectReference
from src.contracts.document import DocumentResult
from src.contracts.enums import ProcessingStatus
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.scoring_orchestration import handler
from src.scoring_orchestration.duplicates import detect_duplicate_images

CLAIM_ID = "CLM-TEST-001"
BUCKET = "claims-test-bucket"


def reference(key: str) -> S3ObjectReference:
    return S3ObjectReference(
        bucket=BUCKET,
        key=key,
        version_id="version-001",
    )


@pytest.fixture
def images():
    return [
        reference(
            f"claims/{CLAIM_ID}/images/damage_01.jpg"
        ),
        reference(
            f"claims/{CLAIM_ID}/images/damage_02.jpg"
        ),
    ]


@pytest.fixture
def document_reference():
    return reference(
        f"claims/{CLAIM_ID}/results/documents/"
        "job-001/document_result.json"
    )


@pytest.fixture
def vision_reference():
    return reference(
        f"claims/{CLAIM_ID}/results/vision/"
        "job-002/vision_result.json"
    )


@pytest.fixture
def document():
    return DocumentResult.model_validate(
        {
            "claim_id": CLAIM_ID,
            "status": "success",
            "fields": {
                "claimed_amount": 1500,
                "currency": "USD",
                "accident_date": "2026-11-15",
                "date_reported": "2026-11-16",
            },
            "overall_confidence": 0.98,
        }
    )


@pytest.fixture
def vision(images):
    return VisionResult.model_validate(
        {
            "claim_id": CLAIM_ID,
            "status": "success",
            "model_version": "yolo_cardd_v1",
            "overall_confidence": 0.91,
            "images": [
                {
                    "image": image.model_dump(mode="json"),
                    "status": "success",
                    "detections": [],
                }
                for image in images
            ],
        }
    )


@pytest.fixture
def scoring():
    return ScoringResult.model_validate(
        {
            "claim_id": CLAIM_ID,
            "status": "success",
            "severity": {
                "score": 0.10,
                "level": "low",
                "model_version": "heuristic_v1",
                "confidence": 0.90,
            },
            "fraud": {
                "score": 0.12,
                "model_version": "xgb_v1",
                "confidence": 0.90,
            },
            "duplicate_image_detected": None,
            "processing_time_ms": 100,
        }
    )


@pytest.fixture
def event(images, document_reference, vision_reference):
    return {
        "action": "score",
        "claim_id": CLAIM_ID,
        "document_reference": document_reference.model_dump(
            mode="json"
        ),
        "vision_reference": vision_reference.model_dump(
            mode="json"
        ),
        "images": [
            image.model_dump(mode="json")
            for image in images
        ],
    }


@pytest.fixture
def storage(
    monkeypatch,
    document,
    vision,
    document_reference,
    vision_reference,
):
    mock = Mock()

    def download_json(ref):
        if ref == document_reference:
            return document.model_dump(mode="json")

        if ref == vision_reference:
            return vision.model_dump(mode="json")

        raise ValueError("Unexpected reference")

    mock.download_json.side_effect = download_json

    mock.download_bytes.side_effect = [
        b"first-image",
        b"second-image",
    ]

    mock.upload_json.side_effect = (
        lambda data, key: reference(key)
    )

    monkeypatch.setattr(
        handler,
        "S3Storage",
        lambda: mock,
    )

    monkeypatch.setattr(
        handler,
        "get_settings",
        lambda: SimpleNamespace(
            claims_bucket=BUCKET,
        ),
    )

    return mock


@pytest.fixture
def lambda_client(monkeypatch, scoring):
    mock = Mock()

    def invoke(**kwargs):
        return {
            "StatusCode": 200,
            "Payload": BytesIO(
                json.dumps(
                    {
                        "statusCode": 200,
                        "body": scoring.model_dump_json(),
                    }
                ).encode()
            ),
        }

    mock.invoke.side_effect = invoke

    monkeypatch.setattr(
        handler,
        "get_aws_client",
        lambda service: mock,
    )

    monkeypatch.setenv(
        "SCORING_FUNCTION_NAME",
        "insurance-claims-scoring-fn",
    )

    return mock


def test_unique_images(images):
    storage = Mock()

    storage.download_bytes.side_effect = [
        b"image-one",
        b"image-two",
    ]

    assert detect_duplicate_images(
        images,
        storage,
    ) is False

    assert storage.download_bytes.call_count == 2


def test_duplicate_images(images):
    storage = Mock()

    storage.download_bytes.side_effect = [
        b"same-image",
        b"same-image",
    ]

    assert detect_duplicate_images(
        images,
        storage,
    ) is True


def test_single_image(images):
    storage = Mock()

    storage.download_bytes.return_value = b"image"

    assert detect_duplicate_images(
        images[:1],
        storage,
    ) is False


def test_empty_image_list():
    with pytest.raises(ValueError):
        detect_duplicate_images([], Mock())


def test_empty_image_content(images):
    storage = Mock()
    storage.download_bytes.return_value = b""

    with pytest.raises(ValueError, match="empty"):
        detect_duplicate_images(images, storage)


def test_unversioned_image(images):
    images[0].version_id = None

    storage = Mock()

    with pytest.raises(ValueError, match="version"):
        detect_duplicate_images(images, storage)

    storage.download_bytes.assert_not_called()


def test_duplicate_download_failure(images):
    storage = Mock()

    storage.download_bytes.side_effect = RuntimeError(
        "S3 unavailable"
    )

    with pytest.raises(RuntimeError, match="S3 unavailable"):
        detect_duplicate_images(images, storage)


def test_successful_scoring(
    event,
    storage,
    lambda_client,
):
    result = handler.lambda_handler(event, None)

    assert result["claim_id"] == CLAIM_ID
    assert result["status"] == "success"
    assert result["duplicate_image_detected"] is False

    lambda_client.invoke.assert_called_once()

    arguments = lambda_client.invoke.call_args.kwargs

    assert arguments["FunctionName"] == (
        "insurance-claims-scoring-fn"
    )

    payload = json.loads(arguments["Payload"])

    assert payload["claim"]["claimed_amount"] == 1500
    assert payload["vision_result"]["claim_id"] == CLAIM_ID

    assert storage.upload_json.call_count == 2

    persisted = storage.upload_json.call_args.args[0]

    assert persisted["duplicate_image_detected"] is False
    assert persisted["raw_result"]["version_id"]
    assert persisted["fraud"]["score"] == 0.12
    assert persisted["severity"]["score"] == 0.10

    assert result["result_reference"]["key"].endswith(
        "/scoring_result.json"
    )


def test_scoring_with_duplicate(
    event,
    storage,
    lambda_client,
):
    storage.download_bytes.side_effect = [
        b"same-image",
        b"same-image",
    ]

    result = handler.lambda_handler(event, None)

    assert result["duplicate_image_detected"] is True

    persisted = storage.upload_json.call_args.args[0]

    assert persisted["duplicate_image_detected"] is True

    lambda_client.invoke.assert_called_once()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bucket", "unexpected-bucket"),
        ("key", "claims/OTHER/results/documents/result.json"),
        ("version_id", None),
        ("version_id", "null"),
    ],
)
def test_invalid_document_reference(
    event,
    storage,
    lambda_client,
    field,
    value,
):
    event["document_reference"][field] = value

    with pytest.raises(ValueError):
        handler.lambda_handler(event, None)

    storage.download_json.assert_not_called()
    lambda_client.invoke.assert_not_called()


def test_invalid_vision_reference(
    event,
    storage,
    lambda_client,
):
    event["vision_reference"]["version_id"] = None

    with pytest.raises(ValueError):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


def test_invalid_image_reference(
    event,
    storage,
    lambda_client,
):
    event["images"][0]["key"] = (
        "claims/OTHER/images/damage.jpg"
    )

    with pytest.raises(ValueError):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


def test_duplicate_image_key(
    event,
    storage,
    lambda_client,
):
    event["images"][1] = event["images"][0].copy()

    with pytest.raises(ValueError, match="Duplicate image key"):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


def test_document_claim_mismatch(
    event,
    document,
    storage,
    lambda_client,
):
    document.claim_id = "OTHER-CLAIM"

    with pytest.raises(ValueError, match="claim ID mismatch"):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


def test_vision_claim_mismatch(
    event,
    vision,
    storage,
    lambda_client,
):
    vision.claim_id = "OTHER-CLAIM"

    with pytest.raises(ValueError, match="claim ID mismatch"):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


@pytest.mark.parametrize(
    "case",
    ["missing", "version", "duplicate"],
)
def test_vision_coverage_mismatch(
    event,
    vision,
    storage,
    lambda_client,
    case,
):
    if case == "missing":
        vision.images.pop()

    elif case == "version":
        vision.images[0].image.version_id = "wrong-version"

    else:
        vision.images[1] = vision.images[0].model_copy(
            deep=True
        )

    with pytest.raises(ValueError, match="exact submitted images"):
        handler.lambda_handler(event, None)

    lambda_client.invoke.assert_not_called()


@pytest.mark.parametrize(
    "currency",
    ["EUR", "TND", None],
)
def test_unsupported_currency(
    event,
    document,
    storage,
    lambda_client,
    currency,
):
    document.fields.currency = currency

    result = handler.lambda_handler(event, None)

    assert result["status"] == "failed"

    lambda_client.invoke.assert_not_called()

    persisted = storage.upload_json.call_args.args[0]

    assert persisted["fraud"] is None
    assert persisted["severity"] is None

    assert any(
        "USD" in warning
        for warning in persisted["warnings"]
    )


def test_missing_claimed_amount(
    event,
    document,
    storage,
    lambda_client,
):
    document.fields.claimed_amount = None

    result = handler.lambda_handler(event, None)

    assert result["status"] == "failed"

    lambda_client.invoke.assert_not_called()


def test_failed_document(
    event,
    document,
    storage,
    lambda_client,
):
    document.status = ProcessingStatus.FAILED

    result = handler.lambda_handler(event, None)

    assert result["status"] == "failed"

    lambda_client.invoke.assert_not_called()


def test_lambda_function_error(
    event,
    storage,
    lambda_client,
):
    lambda_client.invoke.side_effect = None

    lambda_client.invoke.return_value = {
        "StatusCode": 200,
        "FunctionError": "Unhandled",
        "Payload": BytesIO(
            b'{"errorMessage":"Model loading failed"}'
        ),
    }

    with pytest.raises(handler.ScoringInvocationError):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()


@pytest.mark.parametrize("status_code", [400, 500])
def test_lambda_application_error(
    event,
    storage,
    lambda_client,
    status_code,
):
    lambda_client.invoke.side_effect = None

    lambda_client.invoke.return_value = {
        "StatusCode": 200,
        "Payload": BytesIO(
            json.dumps(
                {
                    "statusCode": status_code,
                    "body": '{"error":"Scoring failed"}',
                }
            ).encode()
        ),
    }

    with pytest.raises(handler.ScoringInvocationError):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()


def test_scoring_claim_mismatch(
    event,
    storage,
    lambda_client,
    scoring,
):
    scoring.claim_id = "OTHER-CLAIM"

    with pytest.raises(ValueError, match="claim ID mismatch"):
        handler.lambda_handler(event, None)

    storage.upload_json.assert_not_called()


def test_partial_scoring(
    event,
    storage,
    lambda_client,
    scoring,
):
    scoring.status = ProcessingStatus.PARTIAL
    scoring.fraud = None
    scoring.warnings = ["Fraud scoring failed"]

    result = handler.lambda_handler(event, None)

    assert result["status"] == "partial"

    persisted = storage.upload_json.call_args.args[0]

    assert persisted["fraud"] is None
    assert persisted["severity"] is not None
    assert persisted["warnings"] == ["Fraud scoring failed"]
    assert persisted["duplicate_image_detected"] is False


def test_unsupported_action():
    with pytest.raises(ValueError, match="Unsupported"):
        handler.lambda_handler(
            {"action": "unknown"},
            None,
        )
