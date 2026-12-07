import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "src"

PACKAGE_DIR = ROOT / "artifacts/lambda/submission-package"

OUTPUT_FILE = ROOT / "artifacts/lambda/submission.zip"

REQUIRED_PACKAGES = (
    "contracts",
    "core",
    "ingestion",
    "submission",
    "review",
)

MAX_UNCOMPRESSED_SIZE = 250 * 1024 * 1024


def copy_application_code() -> None:
    target = PACKAGE_DIR / "src"

    if target.exists():
        shutil.rmtree(target)

    target.mkdir(parents=True)

    shutil.copy2(
        SOURCE_DIR / "__init__.py",
        target / "__init__.py",
    )

    for package in REQUIRED_PACKAGES:
        shutil.copytree(
            SOURCE_DIR / package,
            target / package,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.pyo",
            ),
        )


def validate_package() -> None:

    required_files = [
        PACKAGE_DIR / "src/submission/handler.py",
        PACKAGE_DIR / "src/submission/schemas.py",
        PACKAGE_DIR / "src/submission/uploads.py",
        PACKAGE_DIR / "src/submission/finalization.py",
        PACKAGE_DIR / "src/submission/queries.py",
        PACKAGE_DIR / "src/submission/reviews.py",
        PACKAGE_DIR / "src/ingestion/repository.py",
        PACKAGE_DIR / "src/review/service.py",
        PACKAGE_DIR / "boto3/__init__.py",
        PACKAGE_DIR / "pydantic/__init__.py",
        PACKAGE_DIR / "pydantic_settings/__init__.py",
    ]

    for file in required_files:
        if not file.is_file():
            raise RuntimeError(f"Missing required package file: {file}")

    linux_binaries = list(
        PACKAGE_DIR.glob("pydantic_core/*cpython-313*x86_64-linux-gnu.so")
    )

    if not linux_binaries:
        raise RuntimeError("Linux-compatible Pydantic binary not found")

    if list(PACKAGE_DIR.rglob("*.pyd")):
        raise RuntimeError("Windows binaries found in Lambda package")


def create_archive() -> None:
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(
        file
        for file in PACKAGE_DIR.rglob("*")
        if file.is_file()
        and "__pycache__" not in file.parts
        and file.suffix not in {".pyc", ".pyo"}
    )

    uncompressed_size = sum(file.stat().st_size for file in files)

    if uncompressed_size > MAX_UNCOMPRESSED_SIZE:
        raise RuntimeError("Lambda package exceeds the uncompressed size limit")

    with ZipFile(
        OUTPUT_FILE,
        mode="w",
        compression=ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for file in files:
            archive.write(
                file,
                file.relative_to(PACKAGE_DIR).as_posix(),
            )

    with ZipFile(OUTPUT_FILE) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")

    print("\nSubmission Lambda package created")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Files: {len(files)}")
    print(f"Uncompressed: {uncompressed_size / 1024**2:.2f} MiB")
    print(f"Compressed: {OUTPUT_FILE.stat().st_size / 1024**2:.2f} MiB")


def main() -> None:
    if not PACKAGE_DIR.is_dir():
        raise RuntimeError("Install Lambda dependencies before packaging")

    copy_application_code()
    validate_package()
    create_archive()


if __name__ == "__main__":
    main()
