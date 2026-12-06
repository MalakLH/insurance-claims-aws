import json
import time
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

from src.contracts.claim import ClaimManifest
from src.contracts.enums import ClaimStatus, ProcessingStatus
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.ingestion.service import (
    IngestionService,
    build_workflow_input,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

DATASET_DIR = Path("data/generated/dataset/claims/CLM-00001")

DOCUMENT_PATH = DATASET_DIR / "claim.pdf"

WORKFLOW_TIMEOUT_SECONDS = 660
POLL_INTERVAL_SECONDS = 3


@pytest.fixture(scope="module", autouse=True)
def require_manual_ingestion_mode():
    settings = get_settings()

    configuration = get_aws_client("s3").get_bucket_notification_configuration(
        Bucket=settings.claims_bucket,
    )

    if "EventBridgeConfiguration" in configuration:
        pytest.skip("Requires automatic S3 EventBridge delivery to be disabled.")


@pytest.fixture
def service():
    return IngestionService()


@pytest.fixture
def storage():
    return S3Storage()


@pytest.fixture
def submission(storage):
    assert DOCUMENT_PATH.is_file(), f"Missing test document: {DOCUMENT_PATH}"

    claim_id = f"INGEST-TEST-{uuid4().hex}"
    prefix = f"claims/{claim_id}"

    document = storage.upload_file(
        DOCUMENT_PATH,
        f"{prefix}/documents/claim.pdf",
    )

    # Valid JPEG placeholder.
    # Vision inference is not part of this workflow yet.
    buffer = BytesIO()

    Image.new(
        "RGB",
        (256, 256),
        color=(180, 180, 180),
    ).save(buffer, format="JPEG")

    image = storage.upload_bytes(
        data=buffer.getvalue(),
        key=f"{prefix}/images/damage.jpg",
        content_type="image/jpeg",
    )

    manifest = ClaimManifest(
        claim_id=claim_id,
        claimant_id="TEST-CUSTOMER",
        document=document,
        images=[image],
    )

    reference = storage.upload_bytes(
        data=manifest.model_dump_json().encode("utf-8"),
        key=f"{prefix}/manifest.json",
        content_type="application/json",
    )

    assert document.version_id
    assert image.version_id
    assert reference.version_id

    event = {
        "source": "aws.s3",
        "detail-type": "Object Created",
        "detail": {
            "bucket": {
                "name": reference.bucket,
            },
            "object": {
                "key": reference.key,
                "version-id": reference.version_id,
            },
        },
    }

    return manifest, reference, event


def wait_for_execution(service, execution_arn):
    deadline = time.monotonic() + WORKFLOW_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        response = service.stepfunctions.describe_execution(
            executionArn=execution_arn,
        )

        status = response["status"]

        print("Workflow status:", status)

        if status == "SUCCEEDED":
            return response

        if status != "RUNNING":
            pytest.fail(
                f"Workflow ended with status {status}: "
                f"{response.get('error', '')} "
                f"{response.get('cause', '')}"
            )

        time.sleep(POLL_INTERVAL_SECONDS)

    pytest.fail("Workflow did not finish before timeout")


def verify_document_output(response, claim_id):
    output = json.loads(response["output"])

    assert output["claim_id"] == claim_id
    assert output["status"] == ProcessingStatus.SUCCESS.value

    document_result = output["document_result"]

    assert document_result["claim_id"] == claim_id
    assert document_result["status"] == ProcessingStatus.SUCCESS.value
    assert not document_result["missing_fields"]
    assert not document_result["warnings"]

    fields = document_result["fields"]

    assert fields["policy_number"] == "MOT-2026-00001"
    assert fields["claimant_name"] == "Lucas Miller"
    assert fields["claimed_amount"] == 649.0
    assert fields["currency"] == "EUR"

    assert document_result["overall_confidence"] >= 0.85

    print("\nDocument processing verified")
    print("Claimant:", fields["claimant_name"])
    print("Amount:", fields["claimed_amount"])
    print("Confidence:", document_result["overall_confidence"])

    return output


def test_real_ingestion_and_duplicate(
    service,
    storage,
    submission,
):
    manifest, reference, event = submission

    print("\nSubmitting claim:", manifest.claim_id)

    first = service.process_event(event)

    assert first.claim_id == manifest.claim_id
    assert first.registration_created is True
    assert first.status == ClaimStatus.PROCESSING.value
    assert first.execution_arn

    record = service.repository.get_claim(manifest.claim_id)

    assert record is not None
    assert record["status"] == ClaimStatus.PROCESSING.value
    assert record["execution_arn"] == first.execution_arn
    assert record["manifest_version_id"] == reference.version_id

    print("Claim registered in DynamoDB")
    print("Execution:", first.execution_arn)

    # Submit the same event while the execution may be running.
    duplicate = service.process_event(event)

    assert duplicate.registration_created is False
    assert duplicate.execution_reused is True
    assert duplicate.execution_arn == first.execution_arn

    print("Duplicate event correctly handled")

    response = wait_for_execution(
        service,
        first.execution_arn,
    )

    output = verify_document_output(
        response,
        manifest.claim_id,
    )

    # Verify that the normalized result exists in S3.
    from src.contracts.common import S3ObjectReference

    result_reference = S3ObjectReference.model_validate(output["result_reference"])

    persisted = storage.download_json(result_reference)

    assert persisted == output["document_result"]

    print("Persisted document result verified")

    # Replay again after the execution has finished.
    replay = service.process_event(event)

    assert replay.registration_created is False
    assert replay.execution_reused is True
    assert replay.execution_arn == first.execution_arn

    assert service.repository.get_claim(manifest.claim_id) == record

    print("Completed execution correctly reused")


def test_real_execution_recovery(service, submission):
    manifest, reference, event = submission

    # Simulate a previous ingestion attempt that registered
    # the claim and started the workflow, but crashed before
    # recording the execution ARN in DynamoDB.

    registration = service.repository.register_claim(
        manifest,
        reference,
    )

    assert registration.created is True

    execution = service.stepfunctions.start_execution(
        stateMachineArn=service.state_machine_arn,
        name=registration.item["execution_name"],
        input=build_workflow_input(manifest),
    )

    original_arn = execution["executionArn"]

    record = service.repository.get_claim(manifest.claim_id)

    assert record["status"] == ClaimStatus.SUBMITTED.value
    assert "execution_arn" not in record

    print("\nSimulated interrupted ingestion")
    print("Original execution:", original_arn)

    # Wait until the original execution closes so that
    # recovery exercises ExecutionAlreadyExists handling.
    response = wait_for_execution(
        service,
        original_arn,
    )

    verify_document_output(
        response,
        manifest.claim_id,
    )

    recovered = service.process_event(event)

    assert recovered.registration_created is False
    assert recovered.execution_reused is True
    assert recovered.execution_arn == original_arn

    updated = service.repository.get_claim(manifest.claim_id)

    assert updated["status"] == ClaimStatus.PROCESSING.value
    assert updated["execution_arn"] == original_arn

    print("Interrupted ingestion successfully recovered")
    print("Original execution ARN preserved")
