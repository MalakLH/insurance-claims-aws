import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from src.contracts.claim import ClaimManifest
from src.contracts.common import S3ObjectReference
from src.contracts.enums import ClaimStatus, ProcessingStatus
from src.core.aws import get_aws_client
from src.core.storage import S3Storage
from src.ingestion.repository import ClaimRepository
from src.submission.finalization import (
    FinalizationService,
    InvalidUploadError,
    SubmissionConflictError,
)
from src.submission.schemas import (
    CreateUploadsRequest,
    DocumentUploadRequest,
    ImageUploadRequest,
    PresignedUpload,
    SubmitClaimRequest,
    UploadedFile,
)
from src.submission.uploads import UploadService
from tests.integration.test_event_driven_ingestion_aws import (
    DOCUMENT_PATH,
    create_test_image,
    wait_for_registration,
    wait_for_workflow,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]


def upload_file(
    upload: PresignedUpload,
    data: bytes,
) -> UploadedFile:
    request = Request(
        url=upload.url,
        data=data,
        headers=upload.headers,
        method="PUT",
    )

    with urlopen(request, timeout=30) as response:
        assert response.status == 200

        version_id = response.headers.get("x-amz-version-id")

    assert version_id
    assert version_id != "null"

    return UploadedFile(
        key=upload.key,
        version_id=version_id,
    )


def test_complete_claim_submission():
    storage = S3Storage()
    repository = ClaimRepository()
    stepfunctions = get_aws_client("stepfunctions")

    upload_service = UploadService(storage)
    finalization_service = FinalizationService(storage)

    configuration = storage.client.get_bucket_notification_configuration(
        Bucket=storage.bucket,
    )

    assert "EventBridgeConfiguration" in configuration

    assert DOCUMENT_PATH.is_file(), f"Missing synthetic document: {DOCUMENT_PATH}"

    document_bytes = DOCUMENT_PATH.read_bytes()
    image_bytes = create_test_image()

    started = time.monotonic()

    # ----------------------------------------------
    # 1. Generate upload URLs
    # ----------------------------------------------

    uploads = upload_service.create_uploads(
        CreateUploadsRequest(
            claimant_id="TEST-CUSTOMER",
            document=DocumentUploadRequest(
                content_type="application/pdf",
                size_bytes=len(document_bytes),
            ),
            images=[
                ImageUploadRequest(
                    content_type="image/jpeg",
                    size_bytes=len(image_bytes),
                )
            ],
        )
    )

    claim_id = uploads.claim_id

    print("\nClaim ID:", claim_id)
    print("Presigned URLs generated")

    # ----------------------------------------------
    # 2. Upload files through HTTP
    # ----------------------------------------------

    document = upload_file(
        uploads.document,
        document_bytes,
    )

    image = upload_file(
        uploads.images[0],
        image_bytes,
    )

    print("Document and photograph uploaded")

    manifest_key = f"claims/{claim_id}/manifest.json"

    manifest_reference = S3ObjectReference(
        bucket=storage.bucket,
        key=manifest_key,
    )

    assert not storage.object_exists(manifest_reference)
    assert repository.get_claim(claim_id) is None

    submission = SubmitClaimRequest(
        claimant_id="TEST-CUSTOMER",
        document=document,
        images=[image],
    )

    # ----------------------------------------------
    # 3. Reject invalid submission
    # ----------------------------------------------

    invalid_submission = SubmitClaimRequest(
        claimant_id="TEST-CUSTOMER",
        document=UploadedFile(
            key="claims/OTHER-CLAIM/documents/claim.pdf",
            version_id=document.version_id,
        ),
        images=[image],
    )

    with pytest.raises(InvalidUploadError):
        finalization_service.submit(
            claim_id,
            invalid_submission,
        )

    assert not storage.object_exists(manifest_reference)
    assert repository.get_claim(claim_id) is None

    print("Invalid submission correctly rejected")

    # ----------------------------------------------
    # 4. Finalize valid submission
    # ----------------------------------------------

    submission_started = time.monotonic()

    accepted = finalization_service.submit(
        claim_id,
        submission,
    )

    assert accepted.claim_id == claim_id
    assert accepted.status == "accepted"
    assert accepted.manifest_key == manifest_key
    assert accepted.manifest_version_id
    assert not accepted.already_submitted

    print("Claim submission accepted")

    manifest_reference = S3ObjectReference(
        bucket=storage.bucket,
        key=accepted.manifest_key,
        version_id=accepted.manifest_version_id,
    )

    manifest = ClaimManifest.model_validate(storage.download_json(manifest_reference))

    assert manifest.claim_id == claim_id
    assert manifest.claimant_id == "TEST-CUSTOMER"
    assert manifest.document.key == document.key
    assert manifest.document.version_id == document.version_id
    assert manifest.images[0].key == image.key
    assert manifest.images[0].version_id == image.version_id

    print("Persisted manifest verified")

    # ----------------------------------------------
    # 5. Verify idempotent submission
    # ----------------------------------------------

    retry = finalization_service.submit(
        claim_id,
        submission,
    )

    assert retry.already_submitted
    assert retry.manifest_version_id == accepted.manifest_version_id

    print("Identical retry reused existing manifest")

    # ----------------------------------------------
    # 6. Reject conflicting submission
    # ----------------------------------------------

    conflicting_submission = SubmitClaimRequest(
        claimant_id="DIFFERENT-CUSTOMER",
        document=document,
        images=[image],
    )

    with pytest.raises(SubmissionConflictError):
        finalization_service.submit(
            claim_id,
            conflicting_submission,
        )

    versions = storage.client.list_object_versions(
        Bucket=storage.bucket,
        Prefix=manifest_key,
    )

    manifest_versions = [
        version
        for version in versions.get("Versions", [])
        if version["Key"] == manifest_key
    ]

    assert len(manifest_versions) == 1

    assert manifest_versions[0]["VersionId"] == accepted.manifest_version_id

    print("Conflicting submission rejected")
    print("Exactly one manifest version exists")

    # ----------------------------------------------
    # 7. Wait for automatic claim registration
    # ----------------------------------------------

    record = wait_for_registration(
        repository,
        claim_id,
    )

    registration_time = time.monotonic() - submission_started

    assert record["claim_id"] == claim_id
    assert record["claimant_id"] == "TEST-CUSTOMER"
    assert record["status"] == ClaimStatus.PROCESSING.value

    assert record["manifest_version_id"] == accepted.manifest_version_id

    execution_arn = record["execution_arn"]

    print("Automatic claim registration verified")
    print("Execution ARN:", execution_arn)

    # ----------------------------------------------
    # 8. Wait for Step Functions
    # ----------------------------------------------

    execution = wait_for_workflow(
        stepfunctions,
        execution_arn,
    )

    output = json.loads(execution["output"])

    assert output["claim_id"] == claim_id
    assert output["status"] == ProcessingStatus.SUCCESS.value

    document_result = output["document_result"]

    assert document_result["claim_id"] == claim_id

    assert document_result["status"] == ProcessingStatus.SUCCESS.value

    assert document_result["missing_fields"] == []
    assert document_result["warnings"] == []

    # ----------------------------------------------
    # 9. Verify actual extracted information
    # ----------------------------------------------

    fields = document_result["fields"]

    assert fields["policy_number"] == "MOT-2026-00001"
    assert fields["claimant_name"] == "Lucas Miller"
    assert fields["claimed_amount"] == 649.0
    assert fields["currency"] == "EUR"

    assert document_result["overall_confidence"] >= 0.85

    print("Extracted claim information verified")

    # ----------------------------------------------
    # 10. Verify persisted processing results
    # ----------------------------------------------

    result_reference = S3ObjectReference.model_validate(output["result_reference"])

    assert result_reference.version_id

    persisted_result = storage.download_json(result_reference)

    assert persisted_result == document_result

    raw_reference = S3ObjectReference.model_validate(document_result["raw_result"])

    assert raw_reference.version_id

    raw_result = storage.download_json(raw_reference)

    assert raw_result

    # ----------------------------------------------
    # 11. Verify retry after processing
    # ----------------------------------------------

    final_retry = finalization_service.submit(
        claim_id,
        submission,
    )

    assert final_retry.already_submitted

    assert final_retry.manifest_version_id == accepted.manifest_version_id

    final_record = repository.get_claim(claim_id)

    assert final_record["execution_arn"] == execution_arn

    completed = time.monotonic()

    # ----------------------------------------------
    # 12. Save project evidence
    # ----------------------------------------------

    summary = {
        "claim_id": claim_id,
        "execution_arn": execution_arn,
        "workflow_status": execution["status"],
        "claim_status": final_record["status"],
        "document_status": document_result["status"],
        "document_confidence": (document_result["overall_confidence"]),
        "manifest_versions_verified": len(manifest_versions),
        "idempotent_retry_verified": True,
        "conflicting_submission_rejected": True,
        "invalid_submission_rejected": True,
        "registration_observed_seconds": round(
            registration_time,
            3,
        ),
        "submission_to_verification_seconds": round(
            completed - submission_started,
            3,
        ),
        "total_test_flow_seconds": round(
            completed - started,
            3,
        ),
    }

    output_dir = Path("data/generated/submission_smoke") / claim_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts = {
        "summary.json": summary,
        "manifest.json": manifest.model_dump(mode="json"),
        "claim_record.json": final_record,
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

    print("\nComplete claim submission successful")
    print(json.dumps(summary, indent=2))
    print("Artifacts:", output_dir)
