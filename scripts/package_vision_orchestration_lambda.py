
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = ROOT / "artifacts" / "lambda"

PACKAGE_DIR = (
    ARTIFACTS_DIR / "vision-orchestration-package"
)

ZIP_PATH = (
    ARTIFACTS_DIR / "vision-orchestration.zip"
)

SOURCE_PACKAGES = (
    "contracts",
    "core",
    "vision_orchestration",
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

    native_extensions = list(
        (PACKAGE_DIR / "pydantic_core").glob("*.so")
    )

    if not native_extensions:
        raise RuntimeError(
            "Linux pydantic_core extension not found"
        )

    windows_extensions = list(
        PACKAGE_DIR.rglob("*.pyd")
    )

    if windows_extensions:
        raise RuntimeError(
            "Windows native extensions found in package"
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
        shutil.copy2(source_init, destination_init)
    else:
        destination_init.touch()

    for package in SOURCE_PACKAGES:
        source = source_dir / package
        destination = destination_dir / package

        if not source.is_dir():
            raise RuntimeError(
                f"Source package not found: {source}"
            )

        shutil.copytree(
            source,
            destination,
            ignore=IGNORE_PATTERNS,
        )

        print(f"Copied src/{package}")

    handler = (
        destination_dir
        / "vision_orchestration"
        / "handler.py"
    )

    if not handler.is_file():
        raise RuntimeError("Lambda handler not found")


def create_archive() -> None:
    ZIP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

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

            relative_path = path.relative_to(PACKAGE_DIR)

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

    compressed_size = ZIP_PATH.stat().st_size

    if uncompressed_size > 250 * 1024 * 1024:
        raise RuntimeError(
            "Package exceeds Lambda uncompressed size limit"
        )

    print("\nLambda package created")
    print(f"Path: {ZIP_PATH}")
    print(f"Files: {file_count}")
    print(
        f"Compressed size: "
        f"{compressed_size / 1024**2:.2f} MB"
    )
    print(
        f"Uncompressed size: "
        f"{uncompressed_size / 1024**2:.2f} MB"
    )


def validate_archive() -> None:
    required_files = {
        "src/vision_orchestration/handler.py",
        "src/contracts/vision.py",
        "src/core/config.py",
        "src/core/aws.py",
        "src/core/storage.py",
    }

    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = set(archive.namelist())

        missing = required_files - names

        if missing:
            raise RuntimeError(
                f"Missing archive files: {sorted(missing)}"
            )

        forbidden_prefixes = (
            "torch/",
            "ultralytics/",
            "cv2/",
            "src/vision/",
            "src/scoring/",
        )

        for name in names:
            if name.startswith(forbidden_prefixes):
                raise RuntimeError(
                    f"Unexpected ML dependency: {name}"
                )

        corrupted_file = archive.testzip()

        if corrupted_file is not None:
            raise RuntimeError(
                f"Corrupted archive file: {corrupted_file}"
            )

    print("Archive validation passed")


def main() -> None:
    validate_dependencies()
    copy_source_packages()
    create_archive()
    validate_archive()

    print("\nVISION LAMBDA PACKAGE READY")


if __name__ == "__main__":
    main()
