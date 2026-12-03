import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import pytest
from PIL import Image
from pypdf import PdfReader

from src.documents.dataset_generator import DatasetManifest
from src.documents.pdf_generator import format_value
from src.documents.synthetic_data import SyntheticClaim

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_dataset_cli(
    output_dir: Path,
    *extra_args: str,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.generate_claims",
            "--count",
            "4",
            "--seed",
            "42",
            "--incomplete-ratio",
            "0.25",
            "--inconsistent-ratio",
            "0.25",
            "--handwritten-count",
            "0",
            "--output-dir",
            str(output_dir),
            *extra_args,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture(scope="module")
def generated_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset_integration") / "dataset"

    result = run_dataset_cli(root)

    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    manifest_path = root / "dataset_manifest.json"

    assert manifest_path.is_file()

    manifest = DatasetManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )

    return root, manifest, result


def test_cli_executes_successfully(generated_dataset):
    _, _, result = generated_dataset

    assert result.returncode == 0
    assert "Dataset generation completed" in result.stdout
    assert "Total claims: 4" in result.stdout
    assert "Total documents: 12" in result.stdout


def test_dataset_filesystem_structure(generated_dataset):
    root, manifest, _ = generated_dataset

    claims_dir = root / "claims"

    assert claims_dir.is_dir()

    assert len(list(claims_dir.iterdir())) == 4

    expected_files = {
        "claim.pdf",
        "scan_clean.pdf",
        "scan_degraded.jpg",
        "ground_truth.json",
    }

    for entry in manifest.entries:
        claim_dir = claims_dir / entry.claim_id

        assert claim_dir.is_dir()

        actual_files = {path.name for path in claim_dir.iterdir()}

        assert actual_files == expected_files


def test_dataset_file_counts(generated_dataset):
    root, manifest, _ = generated_dataset

    claims_dir = root / "claims"

    assert len(list(claims_dir.rglob("*.pdf"))) == 8

    assert len(list(claims_dir.rglob("*.jpg"))) == 4

    assert len(list(claims_dir.rglob("ground_truth.json"))) == 4

    assert manifest.total_claims == 4
    assert manifest.total_documents == 12


def test_handwritten_generation_is_disabled(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    assert manifest.config.handwritten_count == 0
    assert manifest.blank_form_path is None
    assert manifest.handwritten_assignments == []

    assert not (root / "handwritten").exists()


def test_ground_truth_contract_compatibility(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        path = root / entry.ground_truth_path

        claim = SyntheticClaim.model_validate_json(path.read_text(encoding="utf-8"))

        assert claim.claim_id == entry.claim_id
        assert claim.scenario == entry.scenario

        assert len(claim.fields.model_dump()) == 18


def test_actual_scenario_distribution(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    actual_counts = Counter()

    for entry in manifest.entries:
        claim = SyntheticClaim.model_validate_json(
            (root / entry.ground_truth_path).read_text(encoding="utf-8")
        )

        actual_counts[claim.scenario] += 1

    assert dict(actual_counts) == {
        "complete": 2,
        "incomplete": 1,
        "inconsistent": 1,
    }

    assert dict(actual_counts) == manifest.scenario_counts


def test_scenario_semantics(generated_dataset):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        claim = SyntheticClaim.model_validate_json(
            (root / entry.ground_truth_path).read_text(encoding="utf-8")
        )

        fields = claim.fields

        missing = {name for name, value in fields.model_dump().items() if value is None}

        if claim.scenario == "complete":
            assert not missing

            assert fields.accident_date <= fields.date_reported

        elif claim.scenario == "incomplete":
            assert missing

            assert missing == set(claim.intentionally_missing_fields)

        elif claim.scenario == "inconsistent":
            assert not missing

            assert fields.date_reported < fields.accident_date

            assert "REPORTING_DATE_BEFORE_ACCIDENT" in claim.intentional_inconsistencies


def test_digital_pdf_matches_ground_truth(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        claim = SyntheticClaim.model_validate_json(
            (root / entry.ground_truth_path).read_text(encoding="utf-8")
        )

        digital = next(doc for doc in entry.documents if doc.variant == "digital")

        reader = PdfReader(root / digital.relative_path)

        assert len(reader.pages) == 1

        text = " ".join((reader.pages[0].extract_text() or "").split())

        assert text

        for name, value in claim.fields.model_dump().items():
            if value is None:
                continue

            expected = " ".join(format_value(value).split())

            assert expected in text, (
                f"{entry.claim_id}: missing field {name}={expected}"
            )

        assert "Synthetic insurance document" in text

        assert "REPORTING_DATE_BEFORE_ACCIDENT" not in text

        assert "intentional_inconsistencies" not in text
        assert "intentionally_missing_fields" not in text


def test_clean_scans_are_image_only(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        scan = next(doc for doc in entry.documents if doc.variant == "clean_scan")

        path = root / scan.relative_path

        reader = PdfReader(path)

        assert len(reader.pages) == 1

        assert not (reader.pages[0].extract_text() or "").strip()

        with pymupdf.open(path) as document:
            assert document[0].get_images()


def test_degraded_scans_are_valid_jpegs(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        scan = next(doc for doc in entry.documents if doc.variant == "degraded_scan")

        path = root / scan.relative_path

        with Image.open(path) as image:
            assert image.format == "JPEG"
            assert image.mode == "L"

            assert image.width > 0
            assert image.height > 0

            dpi = image.info.get("dpi")

            assert dpi is not None
            assert dpi == (150, 150)

            image.verify()


def test_scan_resolution_difference(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        clean = next(doc for doc in entry.documents if doc.variant == "clean_scan")

        degraded = next(
            doc for doc in entry.documents if doc.variant == "degraded_scan"
        )

        with pymupdf.open(root / clean.relative_path) as document:
            images = document[0].get_images()

            assert len(images) == 1

            clean_width = images[0][2]
            clean_height = images[0][3]

        with Image.open(root / degraded.relative_path) as image:
            assert clean_width > image.width
            assert clean_height > image.height

            assert clean_width / image.width == pytest.approx(2, rel=0.01)

            assert clean_height / image.height == pytest.approx(2, rel=0.01)


def test_manifest_document_integrity(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    verified = 0

    for entry in manifest.entries:
        for artifact in entry.documents:
            path = root / artifact.relative_path

            assert path.is_file()

            assert path.stat().st_size == (artifact.size_bytes)

            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            assert actual_hash == artifact.sha256

            verified += 1

    assert verified == manifest.total_documents


def test_manifest_paths_are_portable(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    for entry in manifest.entries:
        paths = [
            entry.ground_truth_path,
            *[doc.relative_path for doc in entry.documents],
        ]

        for relative_path in paths:
            path = Path(relative_path)

            assert not path.is_absolute()

            resolved = (root / path).resolve()

            assert resolved.is_relative_to(root.resolve())

            assert resolved.is_file()


def test_manifest_has_no_duplicate_documents(
    generated_dataset,
):
    _, manifest, _ = generated_dataset

    paths = [doc.relative_path for entry in manifest.entries for doc in entry.documents]

    assert len(paths) == len(set(paths))

    assert len(paths) == manifest.total_documents


def test_pipeline_reproducibility(
    generated_dataset,
    tmp_path,
):
    original_root, original_manifest, _ = generated_dataset

    second_root = tmp_path / "reproduced"

    result = run_dataset_cli(second_root)

    assert result.returncode == 0, result.stderr

    second_manifest = DatasetManifest.model_validate_json(
        (second_root / "dataset_manifest.json").read_text(encoding="utf-8")
    )

    assert original_manifest.scenario_counts == second_manifest.scenario_counts

    assert original_manifest.accident_counts == second_manifest.accident_counts

    for first, second in zip(
        original_manifest.entries,
        second_manifest.entries,
        strict=True,
    ):
        assert first.claim_id == second.claim_id

        first_truth = json.loads(
            (original_root / first.ground_truth_path).read_text(encoding="utf-8")
        )

        second_truth = json.loads(
            (second_root / second.ground_truth_path).read_text(encoding="utf-8")
        )

        assert first_truth == second_truth

        first_scan = next(
            doc for doc in first.documents if doc.variant == "degraded_scan"
        )

        second_scan = next(
            doc for doc in second.documents if doc.variant == "degraded_scan"
        )

        with (
            Image.open(original_root / first_scan.relative_path) as first_image,
            Image.open(second_root / second_scan.relative_path) as second_image,
        ):
            assert first_image.size == second_image.size

            assert first_image.tobytes() == second_image.tobytes()


def test_cli_rejects_invalid_configuration(tmp_path):
    root = tmp_path / "invalid"

    result = run_dataset_cli(
        root,
        "--count",
        "0",
    )

    assert result.returncode != 0

    assert not (root / "dataset_manifest.json").exists()


def test_cli_rejects_invalid_scenario_ratios(tmp_path):
    root = tmp_path / "invalid_ratios"

    result = run_dataset_cli(
        root,
        "--incomplete-ratio",
        "0.8",
        "--inconsistent-ratio",
        "0.5",
    )

    assert result.returncode != 0

    assert not (root / "dataset_manifest.json").exists()


def test_cli_does_not_overwrite_existing_dataset(
    generated_dataset,
):
    root, manifest, _ = generated_dataset

    manifest_path = root / "dataset_manifest.json"

    original_bytes = manifest_path.read_bytes()

    result = run_dataset_cli(root)

    assert result.returncode != 0

    assert "not empty" in result.stderr

    assert manifest_path.read_bytes() == original_bytes

    for entry in manifest.entries:
        for artifact in entry.documents:
            path = root / artifact.relative_path

            assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact.sha256


def test_cli_digital_only_mode(tmp_path):
    root = tmp_path / "digital_only"

    result = run_dataset_cli(
        root,
        "--no-scans",
    )

    assert result.returncode == 0, result.stderr

    manifest = DatasetManifest.model_validate_json(
        (root / "dataset_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest.total_claims == 4
    assert manifest.total_documents == 4

    for entry in manifest.entries:
        assert len(entry.documents) == 1

        assert entry.documents[0].variant == "digital"

    assert not list(root.rglob("*.jpg"))
    assert not list(root.rglob("scan_clean.pdf"))
