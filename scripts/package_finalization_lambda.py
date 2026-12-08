
"""Package the insurance claims finalization Lambda."""

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = ROOT / "artifacts" / "lambda"

PACKAGE_DIR = ARTIFACTS_DIR / "finalization-package"

ZIP_PATH = ARTIFACTS_DIR / "finalization.zip"

SOURCE_PACKAGES = (
    "contracts",
    "core",
    "finalization",
    "routing",
    "normalization",
    "genai",
    "ingestion",
    "documents",
)

IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".ruff_cache",
)


def validate_dependencies() -> None:
    if not PACKAGE_DIR.is_dir():
        raise RuntimeError(
            f"Package directory not found: {PACKAGE_DIR}"
        )

    required_packages = (
        "boto3",
        "botocore",
        "pydantic",
        "pydantic_core",
        "pydantic_settings",
    )

    for package in required_packages:
        if not (PACKAGE_DIR / package).is_dir():
            raise RuntimeError(
                f"Missing dependency: {package}"
            )

    if not list(
        (PACKAGE_DIR / "pydantic_core").glob("*.so")
    ):
        raise RuntimeError(
            "Linux pydantic_core extension not found"
        )

    if list(PACKAGE_DIR.rglob("*.pyd")):
        raise RuntimeError(
            "Windows native extensions found"
        )

    print("Dependency validation passed")


def copy_source_packages() -> None:
    source_dir = ROOT / "src"
    destination_dir = PACKAGE_DIR / "src"

    if destination_dir.exists():
        shutil.rmtree(destination_dir)

    destination_dir.mkdir(parents=True)

    source_init = source_dir / "__init__.py"
    destination_init = destination_dir / "__init__.py"

    if source_init.exists():
        shutil.copy2(
            source_init,
            destination_init,
        )
    else:
        destination_init.touch()

    for package in SOURCE_PACKAGES:
        source = source_dir / package
        destination = destination_dir / package

        if not source.is_dir():
            raise RuntimeError(
                f"Missing source package: {source}"
            )

        shutil.copytree(
            source,
            destination,
            ignore=IGNORE_PATTERNS,
        )

        print(f"Copied src/{package}")


def create_archive() -> None:
    file_count = 0
    uncompressed_size = 0

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(PACKAGE_DIR.rglob("*")):
            if not path.is_file():
                continue

            relative_path = path.relative_to(
                PACKAGE_DIR
            )

            if "__pycache__" in relative_path.parts:
                continue

            if path.suffix in {".pyc", ".pyo"}:
                continue

            archive.write(
                path,
                arcname=relative_path.as_posix(),
            )

            file_count += 1
            uncompressed_size += path.stat().st_size

    if uncompressed_size > 250 * 1024 * 1024:
        raise RuntimeError(
            "Package exceeds Lambda size limit"
        )

    print(f"Archive: {ZIP_PATH}")
    print(f"Files: {file_count}")

    print(
        f"Compressed size: "
        f"{ZIP_PATH.stat().st_size / 1024**2:.2f} MB"
    )

    print(
        f"Uncompressed size: "
        f"{uncompressed_size / 1024**2:.2f} MB"
    )


def validate_archive() -> None:
    required_files = {
        "src/finalization/handler.py",
        "src/routing/engine.py",
        "src/normalization/validator.py",
        "src/genai/summary.py",
        "src/ingestion/repository.py",
        "src/contracts/decision.py",
        "src/contracts/document.py",
        "src/contracts/vision.py",
        "src/contracts/scoring.py",
        "src/contracts/feedback.py",
        "src/core/storage.py",
        "src/core/aws.py",
        "src/core/config.py",
    }

    forbidden_prefixes = (
        "torch/",
        "ultralytics/",
        "xgboost/",
        "sklearn/",
        "shap/",
        "pandas/",
        "numpy/",
        "cv2/",
        "src/scoring/",
        "src/vision/",
    )

    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = set(archive.namelist())

        missing = required_files - names

        if missing:
            raise RuntimeError(
                f"Missing archive files: {sorted(missing)}"
            )

        for name in names:
            if name.startswith(forbidden_prefixes):
                raise RuntimeError(
                    f"Unexpected ML dependency: {name}"
                )

        corrupted = archive.testzip()

        if corrupted is not None:
            raise RuntimeError(
                f"Corrupted archive file: {corrupted}"
            )

    print("Archive validation passed")


def main() -> None:
    validate_dependencies()
    copy_source_packages()
    create_archive()
    validate_archive()

    print("\nFINALIZATION LAMBDA PACKAGE READY")


if __name__ == "__main__":
    main()
