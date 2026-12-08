import json
import time
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus, ProcessingStatus
from src.core.aws import get_aws_client
from src.core.config import get_settings
from src.core.storage import S3Storage
from src.ingestion.repository import ClaimRepository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

DATASET_DIR = Path("data/generated/dataset/claims/CLM-00001")

DOCUMENT_PATH = DATASET_DIR / "claim.pdf"

REGISTRATION_TIMEOUT_SECONDS = 120
WORKFLOW_TIMEOUT_SECONDS = 660
POLL_INTERVAL_SECONDS = 3


@pytest.fixture
def storage():
    return S3Storage()


@pytest.fixture
def repository():
    return ClaimRepository()


@pytest.fixture
def stepfunctions():
    return get_aws_client("stepfunctions")


@pytest.fixture(scope="module", autouse=True)
def require_eventbridge_enabled():
    settings = get_settings()

    configuration = get_aws_client("s3").get_bucket_notification_configuration(
        Bucket=settings.claims_bucket,
    )

    assert "EventBridgeConfiguration" in configuration, (
        "S3 EventBridge delivery must be enabled"
    )


def create_test_image() -> bytes:
    buffer = BytesIO()

    Image.new(
        "RGB",
        (256, 256),
        color=(128, 128, 128),
    ).save(buffer, format="JPEG")

    return buffer.getvalue()


def wait_for_registration(
    repository,
    claim_id,
):
    deadline = time.monotonic() + REGISTRATION_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        record = repository.get_claim(claim_id)

        if record:
            print(
                "Claim status:",
                record["status"],
            )

            if record.get("execution_arn"):
                return record
        else:
            print("Waiting for claim registration...")

        time.sleep(POLL_INTERVAL_SECONDS)

    pytest.fail(
        f"Claim {claim_id} was not registered with an execution ARN before timeout"
    )


def wait_for_workflow(
    stepfunctions,
    execution_arn,
):
    deadline = time.monotonic() + WORKFLOW_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        response = stepfunctions.describe_execution(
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

    pytest.fail("Workflow completion timed out")


def test_automatic_claim_processing(
    storage,
    repository,
    stepfunctions,
):
    assert DOCUMENT_PATH.is_file(), f"Missing synthetic document: {DOCUMENT_PATH}"

    claim_id = f"E2E-TEST-{uuid4().hex}"

    print("\nSubmitting claim:", claim_id)

    # ----------------------------------------------
    # 1. Upload document and image
    # ----------------------------------------------

    document = storage.upload_file(
        DOCUMENT_PATH,
        f"claims/{claim_id}/documents/claim.pdf",
    )

    image = storage.upload_bytes(
        create_test_image(),
        f"claims/{claim_id}/images/damage.jpg",
        content_type="image/jpeg",
    )

    assert document.version_id
    assert image.version_id

    print("Document and image uploaded")

    # ----------------------------------------------
    # 2. Verify that files alone do not register a claim
    # ----------------------------------------------

    time.sleep(10)

    assert repository.get_claim(claim_id) is None

    print("No premature claim registration detected")

    # ----------------------------------------------
    # 3. Upload manifest last
    # ----------------------------------------------

    manifest = ClaimManifest(
        claim_id=claim_id,
        claimant_id="TEST-CUSTOMER",
        document=document,
        images=[image],
    )

    submission_started = time.monotonic()

    manifest_reference = storage.upload_json(
        manifest.model_dump(mode="json"),
        f"claims/{claim_id}/manifest.json",
    )

    assert manifest_reference.version_id

    print("Manifest uploaded")
    print("Waiting for automatic ingestion...")

    # ----------------------------------------------
    # 4. Observe automatic registration
    # ----------------------------------------------

    record = wait_for_registration(
        repository,
        claim_id,
    )

    registration_time = time.monotonic() - submission_started

    assert record["claim_id"] == claim_id
    assert record["status"] == ClaimStatus.PROCESSING.value

    assert record["manifest_version_id"] == manifest_reference.version_id

    execution_arn = record["execution_arn"]

    print("Automatic registration successful")
    print("Execution ARN:", execution_arn)

    # ----------------------------------------------
    # 5. Observe automatic workflow execution
    # ----------------------------------------------

    response = wait_for_workflow(
        stepfunctions,
        execution_arn,
    )

    output = json.loads(response["output"])

    assert output["claim_id"] == claim_id
    assert output["status"] == ProcessingStatus.SUCCESS.value

    document_result = output["document_result"]

    assert document_result["claim_id"] == claim_id

    assert document_result["status"] == ProcessingStatus.SUCCESS.value

    assert document_result["missing_fields"] == []
    assert document_result["warnings"] == []

    # ----------------------------------------------
    # 6. Verify extracted information
    # ----------------------------------------------

    fields = document_result["fields"]

    assert fields["policy_number"] == "MOT-2026-00001"
    assert fields["claimant_name"] == "Lucas Miller"
    assert fields["claimed_amount"] == 649.0
    assert fields["currency"] == "EUR"

    assert document_result["overall_confidence"] >= 0.85

    # ----------------------------------------------
    # 7. Verify persisted S3 results
    # ----------------------------------------------

    result_reference = S3ObjectReference.model_validate(output["result_reference"])

    persisted_result = storage.download_json(result_reference)

    assert persisted_result == document_result

    raw_reference = S3ObjectReference.model_validate(document_result["raw_result"])

    raw_result = storage.download_json(raw_reference)

    assert raw_result

    total_time = time.monotonic() - submission_started

    # ----------------------------------------------
    # 8. Save evidence for the project report
    # ----------------------------------------------

    output_dir = Path("data/generated/event_driven_smoke") / claim_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = {
        "claim_id": claim_id,
        "execution_arn": execution_arn,
        "workflow_status": response["status"],
        "claim_status": record["status"],
        "document_status": document_result["status"],
        "overall_confidence": document_result["overall_confidence"],
        "registration_observed_seconds": round(
            registration_time,
            3,
        ),
        "total_observed_seconds": round(
            total_time,
            3,
        ),
    }

    artifacts = {
        "summary.json": summary,
        "claim_record.json": record,
        "workflow_output.json": output,
        "document_result.json": document_result,
        "raw_textract.json": raw_result,
    }

    for filename, content in artifacts.items():
        (output_dir / filename).write_text(
            json.dumps(
                content,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

    print("\nAutomatic end-to-end processing successful")
    print(json.dumps(summary, indent=2))
    print("Artifacts:", output_dir)
