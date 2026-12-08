from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from src.contracts.common import S3ObjectReference
from src.vision_orchestration import handler

BUCKET = "claims-test"
IMAGE = {"bucket": BUCKET, "key": "claims/C1/images/damage_01.jpg", "version_id": "v1"}
OUTPUT = f"s3://{BUCKET}/vision-async/output/job.out"
FAILURE = f"s3://{BUCKET}/vision-async/failure/job-error.out"
RAW = {"bucket": BUCKET, "key": "vision-async/output/job.out", "version_id": "r1"}


@pytest.fixture
def dependencies(monkeypatch):
    storage, s3, runtime = Mock(), Mock(), Mock()
    monkeypatch.setattr(handler, "S3Storage", lambda: storage)
    monkeypatch.setattr(
        handler, "get_aws_client",
        lambda name: {"s3": s3, "sagemaker-runtime": runtime}[name],
    )
    monkeypatch.setattr(
        handler, "get_settings",
        lambda: SimpleNamespace(claims_bucket=BUCKET, vision_endpoint_name="vision"),
    )
    storage.upload_json.side_effect = lambda payload, key: S3ObjectReference(
        bucket=BUCKET, key=key, version_id="saved"
    )
    runtime.invoke_endpoint_async.return_value = {
        "InferenceId": "job", "OutputLocation": OUTPUT, "FailureLocation": FAILURE,
    }
    return storage, s3, runtime


def missing(code="404"):
    return ClientError({"Error": {"Code": code, "Message": "test"}}, "HeadObject")


def test_start(dependencies):
    storage, _, runtime = dependencies
    result = handler.lambda_handler({
        "action": "start", "claim_id": "C1",
        "images": [IMAGE], "execution_id": "execution",
    }, None)
    assert result["status"] == "SUBMITTED"
    assert result["output_location"] == OUTPUT
    assert result["failure_location"] == FAILURE
    payload, key = storage.upload_json.call_args.args
    assert payload == {"claim_id": "C1", "images": [IMAGE]}
    assert key.startswith("vision-async/input/C1/")
    kwargs = runtime.invoke_endpoint_async.call_args.kwargs
    assert kwargs["InputLocation"] == f"s3://{BUCKET}/{key}"
    assert kwargs["ContentType"] == "application/json"
    assert kwargs["EndpointName"] == "vision"


@pytest.mark.parametrize("images", [
    [], [IMAGE, IMAGE], [{**IMAGE, "version_id": None}],
    [{**IMAGE, "version_id": "null"}], [{**IMAGE, "bucket": "other"}],
    [{**IMAGE, "key": "claims/C2/images/damage.jpg"}],
])
def test_invalid_images(dependencies, images):
    storage, _, runtime = dependencies
    with pytest.raises(ValueError):
        handler.handle_start({"claim_id": "C1", "images": images, "execution_id": "e"})
    storage.upload_json.assert_not_called()
    runtime.invoke_endpoint_async.assert_not_called()


def test_poll_pending(dependencies):
    _, s3, _ = dependencies
    s3.head_object.side_effect = [missing(), missing()]
    result = handler.handle_poll(
        {"output_location": OUTPUT, "failure_location": FAILURE}
    )
    assert result == {"status": "IN_PROGRESS"}


def test_poll_success(dependencies):
    _, s3, _ = dependencies
    s3.head_object.side_effect = [missing(), {"VersionId": "r1"}]
    result = handler.handle_poll(
        {"output_location": OUTPUT, "failure_location": FAILURE}
    )
    assert result == {"status": "SUCCEEDED", "output_reference": RAW}


def test_poll_failure(dependencies):
    _, s3, _ = dependencies
    s3.head_object.return_value = {"VersionId": "f1"}
    result = handler.handle_poll(
        {"output_location": OUTPUT, "failure_location": FAILURE}
    )
    assert result["status"] == "FAILED"
    assert result["failure_reference"]["version_id"] == "f1"
    assert s3.head_object.call_count == 1


def test_poll_access_denied(dependencies):
    _, s3, _ = dependencies
    s3.head_object.side_effect = missing("403")
    with pytest.raises(ClientError):
        handler.handle_poll({"output_location": OUTPUT, "failure_location": FAILURE})


def test_poll_unversioned(dependencies):
    _, s3, _ = dependencies
    s3.head_object.side_effect = [missing(), {}]
    with pytest.raises(ValueError, match="not versioned"):
        handler.handle_poll({"output_location": OUTPUT, "failure_location": FAILURE})


def finalize_event():
    return {"claim_id": "C1", "images": [IMAGE], "inference_id": "job",
            "output_location": OUTPUT, "output_reference": RAW}


def prediction():
    return {"claim_id": "C1", "status": "success", "model_version": "yolo_cardd_v1",
            "images": [{"image": IMAGE.copy(), "status": "success"}]}


def test_finalize(dependencies):
    storage, _, _ = dependencies
    storage.download_json.return_value = prediction()
    result = handler.handle_finalize(finalize_event())
    assert result["status"] == "success"
    assert result["result_reference"]["version_id"] == "saved"
    storage.download_json.assert_called_once_with(S3ObjectReference.model_validate(RAW))
    payload, key = storage.upload_json.call_args.args
    assert payload["raw_result"] == RAW
    assert key == "claims/C1/results/vision/job/vision_result.json"


@pytest.mark.parametrize(
    "change", ["claim", "version", "missing", "duplicate", "status"]
)
def test_finalize_rejects_invalid_result(dependencies, change):
    storage, _, _ = dependencies
    result = prediction()
    if change == "claim":
        result["claim_id"] = "C2"
    elif change == "version":
        result["images"][0]["image"]["version_id"] = "v2"
    elif change == "missing":
        result["images"] = []
    elif change == "duplicate":
        result["images"] *= 2
    else:
        result["images"][0]["status"] = "failed"
    storage.download_json.return_value = result
    with pytest.raises(ValueError):
        handler.handle_finalize(finalize_event())
    storage.upload_json.assert_not_called()


def test_finalize_partial(dependencies):
    storage, _, _ = dependencies
    result = prediction()
    result["status"] = "partial"
    result["images"][0]["status"] = "failed"
    storage.download_json.return_value = result
    assert handler.handle_finalize(finalize_event())["status"] == "partial"


def test_finalize_wrong_location(dependencies):
    storage, _, _ = dependencies
    event = finalize_event()
    event["output_reference"] = {**RAW, "key": "vision-async/output/other.out"}
    with pytest.raises(ValueError, match="does not match"):
        handler.handle_finalize(event)
    storage.download_json.assert_not_called()
