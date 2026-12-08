import random

import pymupdf
import pytest
from PIL import Image
from pypdf import PdfReader

from src.documents.pdf_generator import generate_claim_pdf
from src.documents.scan_generator import (
    add_noise,
    compress_jpeg,
    generate_scanned_document,
    rasterize_pdf,
    save_scan,
    simulate_scan,
)
from src.documents.synthetic_data import generate_claim


@pytest.fixture
def sample_pdf(tmp_path):
    claim = generate_claim(index=1)

    return generate_claim_pdf(
        claim,
        tmp_path / "claim.pdf",
    )


@pytest.fixture
def sample_image():
    return Image.new(
        "RGB",
        (200, 300),
        color="white",
    )


def test_rasterize_pdf(sample_pdf):
    image = rasterize_pdf(
        sample_pdf,
        dpi=150,
    )

    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.width > 0
    assert image.height > 0


def test_higher_dpi_increases_resolution(sample_pdf):
    low = rasterize_pdf(
        sample_pdf,
        dpi=150,
    )

    high = rasterize_pdf(
        sample_pdf,
        dpi=300,
    )

    assert high.width > low.width
    assert high.height > low.height


def test_rasterize_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        rasterize_pdf(tmp_path / "missing.pdf")


def test_rasterize_invalid_dpi(sample_pdf):
    with pytest.raises(ValueError):
        rasterize_pdf(
            sample_pdf,
            dpi=0,
        )


def test_rasterize_rejects_non_pdf(tmp_path, sample_image):
    path = tmp_path / "image.png"
    sample_image.save(path)

    with pytest.raises(
        ValueError,
        match="Input must be a PDF",
    ):
        rasterize_pdf(path)


def test_rasterize_rejects_multiple_pages(tmp_path):
    path = tmp_path / "multiple.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        document.save(path)

    with pytest.raises(
        ValueError,
        match="Only single-page",
    ):
        rasterize_pdf(path)


def test_noise_changes_pixels(sample_image):
    original = sample_image.convert("L")

    noisy = add_noise(
        original,
        rng=random.Random(42),
        strength=0.10,
    )

    assert noisy.size == original.size
    assert noisy.tobytes() != original.tobytes()


def test_zero_noise_preserves_pixels(sample_image):
    original = sample_image.convert("L")

    result = add_noise(
        original,
        rng=random.Random(42),
        strength=0,
    )

    assert result.tobytes() == original.tobytes()


@pytest.mark.parametrize(
    "strength",
    [-0.1, 1.1],
)
def test_invalid_noise_strength(
    sample_image,
    strength,
):
    with pytest.raises(ValueError):
        add_noise(
            sample_image,
            rng=random.Random(42),
            strength=strength,
        )


def test_jpeg_compression(sample_image):
    result = compress_jpeg(
        sample_image,
        quality=60,
    )

    assert result.size == sample_image.size


@pytest.mark.parametrize(
    "quality",
    [0, 96],
)
def test_invalid_jpeg_quality(
    sample_image,
    quality,
):
    with pytest.raises(ValueError):
        compress_jpeg(
            sample_image,
            quality=quality,
        )


@pytest.mark.parametrize(
    "quality",
    ["clean", "degraded"],
)
def test_scan_is_grayscale(
    sample_image,
    quality,
):
    result = simulate_scan(
        sample_image,
        quality=quality,
    )

    assert result.mode == "L"
    assert result.size == sample_image.size


def test_degraded_scan_changes_pixels(sample_image):
    clean = simulate_scan(
        sample_image,
        quality="clean",
    )

    degraded = simulate_scan(
        sample_image,
        quality="degraded",
    )

    assert clean.tobytes() != degraded.tobytes()


def test_scan_is_reproducible(sample_image):
    first = simulate_scan(
        sample_image,
        quality="degraded",
        seed=42,
    )

    second = simulate_scan(
        sample_image,
        quality="degraded",
        seed=42,
    )

    assert first.tobytes() == second.tobytes()


def test_different_seeds_change_scan(sample_image):
    first = simulate_scan(
        sample_image,
        quality="degraded",
        seed=42,
    )

    second = simulate_scan(
        sample_image,
        quality="degraded",
        seed=100,
    )

    assert first.tobytes() != second.tobytes()


def test_invalid_scan_quality(sample_image):
    with pytest.raises(ValueError):
        simulate_scan(
            sample_image,
            quality="invalid",
        )


@pytest.mark.parametrize(
    "extension",
    [".jpg", ".jpeg", ".png", ".pdf"],
)
def test_save_supported_formats(
    tmp_path,
    sample_image,
    extension,
):
    path = tmp_path / f"scan{extension}"

    result = save_scan(
        sample_image,
        path,
        dpi=150,
    )

    assert result == path
    assert path.exists()
    assert path.stat().st_size > 0

    if extension == ".pdf":
        assert len(PdfReader(path).pages) == 1

    else:
        with Image.open(path) as image:
            assert image.size == sample_image.size


def test_save_invalid_format(tmp_path, sample_image):
    with pytest.raises(ValueError):
        save_scan(
            sample_image,
            tmp_path / "scan.txt",
            dpi=150,
        )


def test_save_invalid_dpi(tmp_path, sample_image):
    with pytest.raises(ValueError):
        save_scan(
            sample_image,
            tmp_path / "scan.png",
            dpi=0,
        )


def test_save_creates_parent_directories(
    tmp_path,
    sample_image,
):
    path = tmp_path / "nested" / "scan.png"

    save_scan(
        sample_image,
        path,
        dpi=150,
    )

    assert path.exists()


@pytest.mark.parametrize(
    "quality",
    ["clean", "degraded"],
)
def test_scanned_pdf_has_no_text_layer(
    sample_pdf,
    tmp_path,
    quality,
):
    output = generate_scanned_document(
        sample_pdf,
        tmp_path / f"{quality}.pdf",
        quality=quality,
    )

    original = PdfReader(sample_pdf)
    scanned = PdfReader(output)

    assert original.pages[0].extract_text().strip()
    assert len(scanned.pages) == 1

    assert not (scanned.pages[0].extract_text() or "").strip()

    with pymupdf.open(output) as document:
        assert document[0].get_images()


def test_generate_scanned_jpeg(
    sample_pdf,
    tmp_path,
):
    output = generate_scanned_document(
        sample_pdf,
        tmp_path / "scan.jpg",
        quality="degraded",
    )

    with Image.open(output) as image:
        assert image.format == "JPEG"
        assert image.mode == "L"


def test_generate_rejects_invalid_quality(
    sample_pdf,
    tmp_path,
):
    with pytest.raises(ValueError):
        generate_scanned_document(
            sample_pdf,
            tmp_path / "scan.pdf",
            quality="invalid",
        )


def test_scan_cannot_overwrite_source(sample_pdf):
    original = sample_pdf.read_bytes()

    with pytest.raises(
        ValueError,
        match="must not overwrite",
    ):
        generate_scanned_document(
            sample_pdf,
            sample_pdf,
        )

    assert sample_pdf.read_bytes() == original
