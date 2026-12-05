import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

BUILD_DIR = ROOT / "artifacts" / "lambda"
PACKAGE_DIR = BUILD_DIR / "package"
ZIP_PATH = BUILD_DIR / "document_processor.zip"

SOURCE_DIRECTORIES = (
    "contracts",
    "core",
    "documents",
    "normalization",
)


def copy_source_code() -> None:
    source_root = ROOT / "src"
    target_root = PACKAGE_DIR / "src"

    if target_root.exists():
        shutil.rmtree(target_root)

    target_root.mkdir(parents=True)

    shutil.copy2(
        source_root / "__init__.py",
        target_root / "__init__.py",
    )

    for directory in SOURCE_DIRECTORIES:
        shutil.copytree(
            source_root / directory,
            target_root / directory,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.pyo",
                ".pytest_cache",
            ),
        )


def validate_package() -> None:
    required_files = [
        PACKAGE_DIR / "src/documents/handler.py",
        PACKAGE_DIR / "src/documents/processor.py",
        PACKAGE_DIR / "src/core/storage.py",
        PACKAGE_DIR / "pydantic/__init__.py",
        PACKAGE_DIR / "boto3/__init__.py",
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    native_libraries = list((PACKAGE_DIR / "pydantic_core").glob("*.so"))

    if not native_libraries:
        raise RuntimeError("Linux-compatible pydantic-core is missing")

    if list(PACKAGE_DIR.rglob("*.pyd")):
        raise RuntimeError("Windows binaries detected in Lambda package")


def create_archive() -> None:
    with ZipFile(
        ZIP_PATH,
        mode="w",
        compression=ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(PACKAGE_DIR.rglob("*")):
            if not path.is_file():
                continue

            if "__pycache__" in path.parts:
                continue

            if path.suffix in {".pyc", ".pyo"}:
                continue

            archive.write(
                path,
                arcname=path.relative_to(PACKAGE_DIR),
            )


def main() -> None:
    if not PACKAGE_DIR.is_dir():
        raise RuntimeError("Install Lambda dependencies before packaging")

    copy_source_code()
    validate_package()
    create_archive()

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)

    print("Lambda package created successfully")
    print("Archive:", ZIP_PATH)
    print(f"Compressed size: {size_mb:.2f} MB")

    with ZipFile(ZIP_PATH) as archive:
        uncompressed_size = sum(item.file_size for item in archive.infolist())

        print("Files:", len(archive.infolist()))

        print(
            "Uncompressed size:",
            f"{uncompressed_size / (1024 * 1024):.2f} MB",
        )

        if uncompressed_size > 250 * 1024 * 1024:
            raise RuntimeError("Lambda uncompressed package limit exceeded")


if __name__ == "__main__":
    main()
