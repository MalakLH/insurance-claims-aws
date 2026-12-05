import json
from pathlib import Path
from uuid import uuid4

import pytest

from src.core.storage import S3Storage
from src.documents.processor import process_document
from src.documents.textract_client import TextractClient

pytestmark = [
    pytest.mark.integration,
    pytest.mark.aws,
]

DATASET_DIR = Path("data/generated/dataset")


def find_complete_claim():
    for path in sorted((DATASET_DIR / "claims").glob("*/ground_truth.json")):
        ground_truth = json.loads(path.read_text(encoding="utf-8"))

        if ground_truth["scenario"] == "complete":
            return path.parent, ground_truth

    raise AssertionError("No complete synthetic claim found")


def test_real_textract_document_pipeline():
    claim_dir, ground_truth = find_complete_claim()

    claim_id = ground_truth["claim_id"]
    document_path = claim_dir / "claim.pdf"

    assert document_path.is_file()

    storage = S3Storage()
    textract = TextractClient()

    prefix = f"smoke/textract/{uuid4()}"

    document = storage.upload_file(
        document_path,
        f"{prefix}/claim.pdf",
    )

    print("\n--- Uploaded document ---")
    print("Claim:", claim_id)
    print("S3 URI:", document.uri)

    job_id = textract.start_analysis(document)

    print("\n--- Textract job ---")
    print("Job ID:", job_id)

    first_response = textract.wait_for_completion(
        job_id,
        timeout_seconds=300,
        poll_interval_seconds=3,
    )

    responses = textract.fetch_results(
        job_id,
        first_response=first_response,
    )

    print("Job status:", first_response["JobStatus"])
    print("Response batches:", len(responses))

    block_count = sum(len(response.get("Blocks", [])) for response in responses)

    print("Total blocks:", block_count)

    output_dir = Path("data/generated/textract_smoke") / claim_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = output_dir / "raw_textract.json"

    raw_path.write_text(
        json.dumps(responses, indent=2),
        encoding="utf-8",
    )

    raw_reference = storage.upload_json(
        responses,
        f"{prefix}/raw_textract.json",
    )

    result = process_document(
        claim_id=claim_id,
        textract_responses=responses,
        raw_result=raw_reference,
    )

    result_path = output_dir / "document_result.json"

    result_path.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    actual = result.fields.model_dump(mode="json")
    expected = ground_truth["fields"]

    matches = 0

    print("\n--- Field comparison ---")

    for field, expected_value in expected.items():
        actual_value = actual.get(field)

        matched = actual_value == expected_value

        if matched:
            matches += 1

        print(
            f"{'MATCH' if matched else 'DIFF'} "
            f"{field}: "
            f"expected={expected_value!r}, "
            f"actual={actual_value!r}"
        )

    print("\n--- Processing summary ---")
    print("Status:", result.status.value)
    print("Confidence:", result.overall_confidence)
    print("Missing fields:", result.missing_fields)
    print("Warnings:", result.warnings)
    print("Exact matches:", f"{matches}/{len(expected)}")
    print("Raw response:", raw_path)
    print("Processed result:", result_path)

    assert first_response["JobStatus"] == "SUCCEEDED"
    assert block_count > 0
    assert result.claim_id == claim_id

    assert result.fields.policy_number == (expected["policy_number"])

    assert result.fields.claimant_name == (expected["claimant_name"])

    assert result.overall_confidence is not None
