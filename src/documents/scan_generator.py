import random
from io import BytesIO
from pathlib import Path
from typing import Literal

import pymupdf
from PIL import Image, ImageEnhance, ImageFilter

ScanQuality = Literal["clean", "degraded"]


def rasterize_pdf(
    pdf_path: str | Path,
    dpi: int = 300,
) -> Image.Image:
    if dpi <= 0:
        raise ValueError("DPI must be positive")

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with pymupdf.open(path) as document:
        if not document.is_pdf:
            raise ValueError("Input must be a PDF")

        if len(document) != 1:
            raise ValueError("Only single-page claim PDFs are supported")

        page = document[0]

        pixmap = page.get_pixmap(
            dpi=dpi,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )

        return Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples,
        )


def add_noise(
    image: Image.Image,
    rng: random.Random,
    strength: float = 0.10,
) -> Image.Image:
    if not 0 <= strength <= 1:
        raise ValueError("Noise strength must be between 0 and 1")

    grayscale = image.convert("L")

    noise = Image.frombytes(
        "L",
        grayscale.size,
        rng.randbytes(grayscale.width * grayscale.height),
    )

    return Image.blend(
        grayscale,
        noise,
        strength,
    )


def compress_jpeg(
    image: Image.Image,
    quality: int,
) -> Image.Image:
    if not 1 <= quality <= 95:
        raise ValueError("JPEG quality must be between 1 and 95")

    buffer = BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=quality,
    )

    buffer.seek(0)

    with Image.open(buffer) as compressed:
        return compressed.copy()


def simulate_scan(
    image: Image.Image,
    quality: ScanQuality = "clean",
    seed: int = 42,
) -> Image.Image:
    if quality not in ("clean", "degraded"):
        raise ValueError("Unsupported scan quality")

    rng = random.Random(seed)

    result = image.convert("L")

    if quality == "clean":
        return compress_jpeg(
            result,
            quality=95,
        )

    # Simulate slightly misaligned paper.
    angle = rng.uniform(-2.5, 2.5)

    result = result.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255,
    )

    # Simulate reduced scanner contrast.
    result = ImageEnhance.Contrast(result).enhance(rng.uniform(0.70, 0.90))

    # Simulate imperfect focus.
    result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.2)))

    # Simulate scanner sensor noise.
    result = add_noise(
        result,
        rng=rng,
        strength=rng.uniform(0.05, 0.12),
    )

    # Simulate lossy document compression.
    return compress_jpeg(
        result,
        quality=rng.randint(45, 70),
    )


def save_scan(
    image: Image.Image,
    output_path: str | Path,
    dpi: int,
) -> Path:
    if dpi <= 0:
        raise ValueError("DPI must be positive")

    path = Path(output_path)
    extension = path.suffix.lower()

    if extension not in (
        ".pdf",
        ".jpg",
        ".jpeg",
        ".png",
    ):
        raise ValueError("Scan output must be PDF, JPG, JPEG or PNG")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if extension == ".pdf":
        image.convert("RGB").save(
            path,
            format="PDF",
            resolution=float(dpi),
            quality=95,
        )

    elif extension in (".jpg", ".jpeg"):
        image.save(
            path,
            format="JPEG",
            quality=95,
            dpi=(dpi, dpi),
        )

    else:
        image.save(
            path,
            format="PNG",
            dpi=(dpi, dpi),
        )

    return path


def generate_scanned_document(
    pdf_path: str | Path,
    output_path: str | Path,
    quality: ScanQuality = "clean",
    seed: int = 42,
) -> Path:
    if quality not in ("clean", "degraded"):
        raise ValueError("Unsupported scan quality")

    if Path(pdf_path).resolve() == Path(output_path).resolve():
        raise ValueError("Scan output must not overwrite source PDF")

    dpi = 300 if quality == "clean" else 150

    image = rasterize_pdf(
        pdf_path,
        dpi=dpi,
    )

    scanned = simulate_scan(
        image,
        quality=quality,
        seed=seed,
    )

    return save_scan(
        scanned,
        output_path,
        dpi=dpi,
    )
