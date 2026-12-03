import hashlib
import json

import pytest
from pydantic import ValidationError
from pypdf import PdfReader

from scripts.generate_claims import main, parse_args
from src.documents.dataset_generator import (
    DatasetConfig,
    DatasetManifest,
    build_dataset,
    calculate_sha256,
)
from src.documents.synthetic_data import SyntheticClaim


@pytest.fixture
def small_dataset(tmp_path):
    root = tmp_path / "dataset"

    manifest = build_dataset(
        root,
        DatasetConfig(
            count=4,
            seed=42,
            incomplete_ratio=0.25,
            inconsistent_ratio=0.25,
            handwritten_count=2,
        ),
    )

    return root, manifest


def test_default_configuration():
    config = DatasetConfig()

    assert config.count == 70
    assert config.seed == 42
    assert config.generate_scans is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 0},
        {"count": -1},
        {"incomplete_ratio": -0.1},
        {"inconsistent_ratio": 1.1},
        {"handwritten_count": -1},
        {
            "incomplete_ratio": 0.8,
            "inconsistent_ratio": 0.5,
        },
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValidationError):
        DatasetConfig(**kwargs)


def test_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"insurance")

    expected = hashlib.sha256(b"insurance").hexdigest()

    assert calculate_sha256(path) == expected


def test_dataset_claim_count(small_dataset):
    _, manifest = small_dataset

    assert manifest.total_claims == 4
    assert len(manifest.entries) == 4


def test_dataset_document_count(small_dataset):
    _, manifest = small_dataset

    assert manifest.total_documents == 12


def test_scenario_distribution(small_dataset):
    _, manifest = small_dataset

    assert manifest.scenario_counts == {
        "complete": 2,
        "incomplete": 1,
        "inconsistent": 1,
    }


def test_accident_distribution(small_dataset):
    _, manifest = small_dataset

    assert sum(manifest.accident_counts.values()) == manifest.total_claims


def test_manifest_is_saved(small_dataset):
    root, manifest = small_dataset

    restored = DatasetManifest.model_validate_json(
        (root / "dataset_manifest.json").read_text(encoding="utf-8")
    )

    assert restored == manifest


def test_ground_truth_matches_entry(small_dataset):
    root, manifest = small_dataset

    for entry in manifest.entries:
        path = root / entry.ground_truth_path

        claim = SyntheticClaim.model_validate_json(path.read_text(encoding="utf-8"))

        assert claim.claim_id == entry.claim_id
        assert claim.scenario == entry.scenario


def test_all_document_variants_exist(small_dataset):
    root, manifest = small_dataset

    for entry in manifest.entries:
        assert {doc.variant for doc in entry.documents} == {
            "digital",
            "clean_scan",
            "degraded_scan",
        }

        for doc in entry.documents:
            assert (root / doc.relative_path).is_file()


def test_document_integrity(small_dataset):
    root, manifest = small_dataset

    for entry in manifest.entries:
        for doc in entry.documents:
            path = root / doc.relative_path

            assert path.stat().st_size == doc.size_bytes

            assert calculate_sha256(path) == doc.sha256


def test_paths_are_relative(small_dataset):
    from pathlib import Path

    _, manifest = small_dataset

    for entry in manifest.entries:
        assert not Path(entry.ground_truth_path).is_absolute()

        for doc in entry.documents:
            assert not Path(doc.relative_path).is_absolute()


def test_clean_scans_have_no_text_layer(
    small_dataset,
):
    root, manifest = small_dataset

    for entry in manifest.entries:
        for doc in entry.documents:
            if doc.variant == "clean_scan":
                reader = PdfReader(root / doc.relative_path)

                assert not (reader.pages[0].extract_text() or "").strip()


def test_handwritten_assignments(small_dataset):
    root, manifest = small_dataset

    assert len(manifest.handwritten_assignments) == 2

    assert manifest.blank_form_path is not None

    assert (root / manifest.blank_form_path).is_file()

    for assignment in manifest.handwritten_assignments:
        path = root / assignment.ground_truth_path

        assert path.is_file()

        claim = SyntheticClaim.model_validate_json(path.read_text(encoding="utf-8"))

        assert claim.claim_id == assignment.claim_id


def test_handwritten_claim_ids_are_separate(
    small_dataset,
):
    _, manifest = small_dataset

    digital_ids = {entry.claim_id for entry in manifest.entries}

    handwritten_ids = {
        assignment.claim_id for assignment in manifest.handwritten_assignments
    }

    assert digital_ids.isdisjoint(handwritten_ids)


def test_dataset_without_scans(tmp_path):
    manifest = build_dataset(
        tmp_path / "digital",
        DatasetConfig(
            count=2,
            generate_scans=False,
            handwritten_count=0,
        ),
    )

    assert manifest.total_documents == 2

    assert all(len(entry.documents) == 1 for entry in manifest.entries)

    assert manifest.blank_form_path is None
    assert manifest.handwritten_assignments == []


def test_nonempty_directory_is_rejected(tmp_path):
    root = tmp_path / "existing"
    root.mkdir()

    existing = root / "important.txt"
    existing.write_text("Keep me")

    with pytest.raises(FileExistsError):
        build_dataset(
            root,
            DatasetConfig(count=1),
        )

    assert existing.read_text() == "Keep me"


def test_existing_empty_directory_is_accepted(
    tmp_path,
):
    root = tmp_path / "empty"
    root.mkdir()

    manifest = build_dataset(
        root,
        DatasetConfig(
            count=1,
            generate_scans=False,
            handwritten_count=0,
        ),
    )

    assert manifest.total_claims == 1


def test_reproducible_ground_truth(tmp_path):
    config = DatasetConfig(
        count=3,
        seed=42,
        generate_scans=False,
        handwritten_count=0,
    )

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"

    first = build_dataset(first_root, config)
    second = build_dataset(second_root, config)

    for a, b in zip(
        first.entries,
        second.entries,
        strict=True,
    ):
        first_data = json.loads(
            (first_root / a.ground_truth_path).read_text(encoding="utf-8")
        )

        second_data = json.loads(
            (second_root / b.ground_truth_path).read_text(encoding="utf-8")
        )

        assert first_data == second_data


def test_cli_defaults():
    args = parse_args([])

    assert args.count == 70
    assert args.seed == 42
    assert args.no_scans is False


def test_cli_generation(tmp_path, capsys):
    root = tmp_path / "cli_dataset"

    main(
        [
            "--count",
            "2",
            "--handwritten-count",
            "0",
            "--no-scans",
            "--output-dir",
            str(root),
        ]
    )

    assert (root / "dataset_manifest.json").is_file()

    output = capsys.readouterr().out

    assert "Total claims: 2" in output
    assert "Total documents: 2" in output
