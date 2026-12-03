import argparse
from pathlib import Path

from src.documents.dataset_generator import (
    DatasetConfig,
    build_dataset,
)


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Generate synthetic automotive insurance claim documents.")
    )

    parser.add_argument(
        "--count",
        type=int,
        default=70,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--incomplete-ratio",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--inconsistent-ratio",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--handwritten-count",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated/dataset"),
    )

    parser.add_argument(
        "--no-scans",
        action="store_true",
        help="Generate digital PDFs only.",
    )

    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    args = parse_args(argv)

    config = DatasetConfig(
        count=args.count,
        seed=args.seed,
        incomplete_ratio=args.incomplete_ratio,
        inconsistent_ratio=args.inconsistent_ratio,
        handwritten_count=args.handwritten_count,
        generate_scans=not args.no_scans,
    )

    print("Generating insurance claim dataset...")
    print("Claims:", config.count)
    print("Seed:", config.seed)
    print("Generate scans:", config.generate_scans)

    manifest = build_dataset(
        output_dir=args.output_dir,
        config=config,
    )

    print("\nDataset generation completed.")
    print("=" * 50)

    print("Total claims:", manifest.total_claims)

    print(
        "Total documents:",
        manifest.total_documents,
    )

    print("\nScenario distribution:")

    for scenario, count in sorted(manifest.scenario_counts.items()):
        print(f"  {scenario}: {count}")

    print("\nAccident distribution:")

    for cause, count in sorted(manifest.accident_counts.items()):
        print(f"  {cause}: {count}")

    print(
        "\nHandwritten assignments:",
        len(manifest.handwritten_assignments),
    )

    print(
        "\nOutput directory:",
        args.output_dir.resolve(),
    )

    print(
        "Manifest:",
        args.output_dir / "dataset_manifest.json",
    )


if __name__ == "__main__":
    main()
