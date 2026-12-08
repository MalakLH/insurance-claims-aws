import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from src.core.storage import S3Storage
from src.documents.processor import process_document
from src.documents.textract_client import TextractClient

DATASET_DIR = Path("data/generated/dataset")
OUTPUT_DIR = Path("data/generated/textract_robustness")


def find_claim(scenario: str):
    for path in sorted((DATASET_DIR / "claims").glob("*/ground_truth.json")):
        truth = json.loads(path.read_text(encoding="utf-8"))

        if truth["scenario"] == scenario:
            return path.parent, truth

    raise RuntimeError(f"No claim found for scenario: {scenario}")


def evaluate_document(
    storage,
    textract,
    claim_dir,
    ground_truth,
    filename,
    variant,
):
    claim_id = ground_truth["claim_id"]
    scenario = ground_truth["scenario"]

    document_path = claim_dir / filename

    if not document_path.is_file():
        raise FileNotFoundError(document_path)

    output_dir = OUTPUT_DIR / claim_id / variant

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = output_dir / "summary.json"

    if summary_path.exists():
        print(f"Using existing evaluation: {claim_id}/{variant}")

        return json.loads(summary_path.read_text(encoding="utf-8"))

    prefix = f"smoke/robustness/{uuid4()}/{claim_id}/{variant}"

    print(f"\n--- {claim_id}: {variant} ---")
    print("Scenario:", scenario)

    started = perf_counter()

    document = storage.upload_file(
        document_path,
        f"{prefix}/{filename}",
    )

    extraction_started = perf_counter()

    job_id = textract.start_analysis(document)

    print("Job ID:", job_id, flush=True)

    first_response = textract.wait_for_completion(job_id)

    responses = textract.fetch_results(
        job_id,
        first_response=first_response,
    )

    extraction_ms = round((perf_counter() - extraction_started) * 1000)

    (output_dir / "raw_textract.json").write_text(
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

    total_ms = round((perf_counter() - started) * 1000)

    (output_dir / "document_result.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    expected = ground_truth["fields"]
    actual = result.fields.model_dump(mode="json")

    differences = {}
    matches = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for field, expected_value in expected.items():
        actual_value = actual.get(field)

        if actual_value == expected_value:
            matches += 1
        else:
            differences[field] = {
                "expected": expected_value,
                "actual": actual_value,
            }

        if expected_value is not None and actual_value == expected_value:
            true_positives += 1

        elif actual_value != expected_value:
            if actual_value is not None:
                false_positives += 1

            if expected_value is not None:
                false_negatives += 1

    precision_denominator = true_positives + false_positives

    recall_denominator = true_positives + false_negatives

    precision = true_positives / precision_denominator if precision_denominator else 0.0

    recall = true_positives / recall_denominator if recall_denominator else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    summary = {
        "claim_id": claim_id,
        "scenario": scenario,
        "variant": variant,
        "textract_status": first_response["JobStatus"],
        "processing_status": result.status.value,
        "total_fields": len(expected),
        "exact_matches": matches,
        "exact_match_accuracy": matches / len(expected),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "overall_confidence": result.overall_confidence,
        "missing_fields": result.missing_fields,
        "warnings": result.warnings,
        "differences": differences,
        "extraction_time_ms": extraction_ms,
        "postprocessing_time_ms": result.processing_time_ms,
        "total_time_ms": total_ms,
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Textract status:", summary["textract_status"])
    print("Processing status:", result.status.value)
    print("Exact matches:", f"{matches}/{len(expected)}")
    print("F1:", round(f1, 4))
    print("Confidence:", result.overall_confidence)
    print("Extraction time:", extraction_ms, "ms")
    print("Missing fields:", result.missing_fields)
    print("Warnings:", result.warnings)
    print("Differences:", differences)

    return summary


def main():
    storage = S3Storage()
    textract = TextractClient()

    complete_dir = DATASET_DIR / "claims" / "CLM-00001"

    complete_truth = json.loads(
        (complete_dir / "ground_truth.json").read_text(encoding="utf-8")
    )

    assert complete_truth["scenario"] == "complete"

    incomplete_dir, incomplete_truth = find_claim("incomplete")

    inconsistent_dir, inconsistent_truth = find_claim("inconsistent")

    cases = [
        (
            complete_dir,
            complete_truth,
            "scan_clean.pdf",
            "clean_scan",
        ),
        (
            complete_dir,
            complete_truth,
            "scan_degraded.jpg",
            "degraded_scan",
        ),
        (
            incomplete_dir,
            incomplete_truth,
            "claim.pdf",
            "digital",
        ),
        (
            inconsistent_dir,
            inconsistent_truth,
            "claim.pdf",
            "digital",
        ),
    ]

    summaries = []

    for claim_dir, truth, filename, variant in cases:
        summary = evaluate_document(
            storage,
            textract,
            claim_dir,
            truth,
            filename,
            variant,
        )

        summaries.append(summary)

    report_path = OUTPUT_DIR / "evaluation_summary.json"

    report_path.write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )

    print("\n--- Final evaluation ---")

    for summary in summaries:
        print(
            summary["claim_id"],
            summary["scenario"],
            summary["variant"],
            f"Accuracy={summary['exact_match_accuracy']:.2%}",
            f"F1={summary['f1']:.4f}",
            f"Status={summary['processing_status']}",
        )

    print("\nReport saved:", report_path)


if __name__ == "__main__":
    main()
