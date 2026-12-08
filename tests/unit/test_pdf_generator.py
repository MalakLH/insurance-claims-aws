from datetime import date

import pytest
from pypdf import PdfReader

from src.contracts.document import NormalizedClaimFields
from src.documents.pdf_generator import (
    SECTIONS,
    format_value,
    generate_blank_form,
    generate_claim_pdf,
)
from src.documents.synthetic_data import generate_claim


def read_pdf_text(path):
    reader = PdfReader(path)

    text = " ".join(page.extract_text() or "" for page in reader.pages)

    return " ".join(text.split())


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        (True, "Yes"),
        (False, "No"),
        (date(2026, 11, 25), "25/11/2026"),
        (2500.0, "2,500.00"),
        (2021, "2021"),
        ("Toyota", "Toyota"),
    ],
)
def test_format_value(value, expected):
    assert format_value(value) == expected


def test_template_contains_all_contract_fields():
    mapped_fields = [field_name for _, mapping in SECTIONS for _, field_name in mapping]

    assert set(mapped_fields) == set(NormalizedClaimFields.model_fields)

    assert len(mapped_fields) == len(set(mapped_fields))


def test_generate_claim_pdf(tmp_path):
    claim = generate_claim(index=1)
    output = tmp_path / "claim.pdf"

    result = generate_claim_pdf(claim, output)

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 0
    assert output.read_bytes().startswith(b"%PDF")


def test_pdf_contains_all_field_labels(tmp_path):
    claim = generate_claim(index=1)

    path = generate_claim_pdf(
        claim,
        tmp_path / "claim.pdf",
    )

    text = read_pdf_text(path)

    for _, mapping in SECTIONS:
        for label, _ in mapping:
            assert label in text


def test_pdf_contains_all_complete_claim_values(tmp_path):
    claim = generate_claim(
        index=1,
        scenario="complete",
    )

    path = generate_claim_pdf(
        claim,
        tmp_path / "claim.pdf",
    )

    text = read_pdf_text(path)

    for value in claim.fields.model_dump().values():
        expected = " ".join(format_value(value).split())

        assert expected in text


def test_incomplete_claim_pdf(tmp_path):
    claim = generate_claim(
        index=1,
        scenario="incomplete",
    )

    path = generate_claim_pdf(
        claim,
        tmp_path / "incomplete.pdf",
    )

    text = read_pdf_text(path)

    assert "None" not in text
    assert "null" not in text

    for field_name in claim.intentionally_missing_fields:
        assert getattr(claim.fields, field_name) is None

    for _, mapping in SECTIONS:
        for label, _ in mapping:
            assert label in text


def test_inconsistent_dates_are_preserved(tmp_path):
    claim = generate_claim(
        index=1,
        scenario="inconsistent",
    )

    path = generate_claim_pdf(
        claim,
        tmp_path / "inconsistent.pdf",
    )

    text = read_pdf_text(path)

    assert format_value(claim.fields.accident_date) in text

    assert format_value(claim.fields.date_reported) in text


def test_pdf_does_not_expose_ground_truth_metadata(tmp_path):
    claim = generate_claim(
        index=1,
        scenario="inconsistent",
    )

    path = generate_claim_pdf(
        claim,
        tmp_path / "claim.pdf",
    )

    text = read_pdf_text(path)

    assert "REPORTING_DATE_BEFORE_ACCIDENT" not in text
    assert "intentional_inconsistencies" not in text
    assert "intentionally_missing_fields" not in text
    assert "scenario" not in text.lower()


def test_pdf_contains_synthetic_notice(tmp_path):
    claim = generate_claim(index=1)

    path = generate_claim_pdf(
        claim,
        tmp_path / "claim.pdf",
    )

    assert "Synthetic insurance document" in read_pdf_text(path)


def test_pdf_creates_parent_directories(tmp_path):
    claim = generate_claim(index=1)

    output = tmp_path / "nested" / "directory" / "claim.pdf"

    generate_claim_pdf(claim, output)

    assert output.exists()


def test_pdf_rejects_invalid_extension(tmp_path):
    claim = generate_claim(index=1)

    with pytest.raises(
        ValueError,
        match="Output path must be a PDF",
    ):
        generate_claim_pdf(
            claim,
            tmp_path / "claim.txt",
        )


@pytest.mark.parametrize("index", range(1, 11))
def test_generated_claim_fits_one_page(tmp_path, index):
    claim = generate_claim(index=index)

    path = generate_claim_pdf(
        claim,
        tmp_path / f"claim_{index}.pdf",
    )

    reader = PdfReader(path)

    assert len(reader.pages) == 1


def test_generate_blank_form(tmp_path):
    output = tmp_path / "blank_form.pdf"

    result = generate_blank_form(output)

    assert result == output
    assert output.exists()
    assert output.read_bytes().startswith(b"%PDF")


def test_blank_form_contains_all_labels(tmp_path):
    path = generate_blank_form(
        tmp_path / "blank.pdf",
    )

    text = read_pdf_text(path)

    for _, mapping in SECTIONS:
        for label, _ in mapping:
            assert label in text


def test_blank_form_contains_no_generated_values(tmp_path):
    path = generate_blank_form(
        tmp_path / "blank.pdf",
    )

    text = read_pdf_text(path)

    assert "MOT-2026-" not in text
    assert "EXT-2026-" not in text
    assert "TEST-00001" not in text


def test_blank_form_fits_one_page(tmp_path):
    path = generate_blank_form(
        tmp_path / "blank.pdf",
    )

    assert len(PdfReader(path).pages) == 1
