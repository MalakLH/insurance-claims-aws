import hashlib
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from src.contracts.common import ContractModel
from src.documents.pdf_generator import (
    generate_blank_form,
    generate_claim_pdf,
)
from src.documents.scan_generator import (
    generate_scanned_document,
)
from src.documents.synthetic_data import (
    ClaimScenario,
    generate_claim,
    generate_dataset,
)

DocumentVariant = Literal[
    "digital",
    "clean_scan",
    "degraded_scan",
]


class DatasetConfig(ContractModel):
    count: int = Field(default=70, ge=1)
    seed: int = 42

    incomplete_ratio: float = Field(
        default=0.25,
        ge=0,
        le=1,
    )

    inconsistent_ratio: float = Field(
        default=0.10,
        ge=0,
        le=1,
    )

    handwritten_count: int = Field(
        default=10,
        ge=0,
    )

    generate_scans: bool = True

    @model_validator(mode="after")
    def validate_ratios(self):
        if (
            self.incomplete_ratio
            + self.inconsistent_ratio
            > 1
        ):
            raise ValueError(
                "Combined scenario ratios cannot exceed 1"
            )

        return self


class DocumentArtifact(ContractModel):
    variant: DocumentVariant
    relative_path: str
    size_bytes: int = Field(gt=0)
    sha256: str


class DatasetEntry(ContractModel):
    claim_id: str
    scenario: ClaimScenario

    ground_truth_path: str

    documents: list[DocumentArtifact] = Field(
        default_factory=list
    )


class HandwrittenAssignment(ContractModel):
    assignment_id: str
    claim_id: str
    ground_truth_path: str


class DatasetManifest(ContractModel):
    schema_version: str = "1.0"

    config: DatasetConfig

    total_claims: int
    total_documents: int

    scenario_counts: dict[str, int]
    accident_counts: dict[str, int]

    entries: list[DatasetEntry]

    blank_form_path: str | None = None

    handwritten_assignments: list[
        HandwrittenAssignment
    ] = Field(default_factory=list)

def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def describe_document(
    path: Path,
    root: Path,
    variant: DocumentVariant,
) -> DocumentArtifact:
    return DocumentArtifact(
        variant=variant,
        relative_path=path.relative_to(root).as_posix(),
        size_bytes=path.stat().st_size,
        sha256=calculate_sha256(path),
    )


def write_json(
    model: ContractModel,
    path: Path,
) -> Path:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        model.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return path

def prepare_handwritten_assignments(
    root: Path,
    config: DatasetConfig,
) -> tuple[
    str | None,
    list[HandwrittenAssignment],
]:
    if config.handwritten_count == 0:
        return None, []

    handwritten_root = root / "handwritten"

    blank_form = generate_blank_form(
        handwritten_root / "blank_form.pdf"
    )

    assignments = []

    for index in range(
        1,
        config.handwritten_count + 1,
    ):
        claim = generate_claim(
            index=config.count + index,
            seed=config.seed,
            scenario="complete",
        )

        assignment_id = f"HW-{index:05d}"

        path = write_json(
            claim,
            handwritten_root
            / "assignments"
            / f"{assignment_id}.json",
        )

        assignments.append(
            HandwrittenAssignment(
                assignment_id=assignment_id,
                claim_id=claim.claim_id,
                ground_truth_path=(
                    path.relative_to(root).as_posix()
                ),
            )
        )

    return (
        blank_form.relative_to(root).as_posix(),
        assignments,
    )

def build_dataset(
    output_dir: str | Path,
    config: DatasetConfig,
) -> DatasetManifest:
    root = Path(output_dir)

    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {root}. "
            "Choose a new directory."
        )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    claims = generate_dataset(
        count=config.count,
        seed=config.seed,
        incomplete_ratio=config.incomplete_ratio,
        inconsistent_ratio=config.inconsistent_ratio,
    )

    entries = []

    for index, claim in enumerate(
        claims,
        start=1,
    ):
        claim_dir = (
            root / "claims" / claim.claim_id
        )

        ground_truth = write_json(
            claim,
            claim_dir / "ground_truth.json",
        )

        digital_pdf = generate_claim_pdf(
            claim,
            claim_dir / "claim.pdf",
        )

        documents = [
            describe_document(
                digital_pdf,
                root,
                variant="digital",
            )
        ]

        if config.generate_scans:
            clean_scan = generate_scanned_document(
                pdf_path=digital_pdf,
                output_path=(
                    claim_dir / "scan_clean.pdf"
                ),
                quality="clean",
                seed=config.seed + index,
            )

            degraded_scan = generate_scanned_document(
                pdf_path=digital_pdf,
                output_path=(
                    claim_dir / "scan_degraded.jpg"
                ),
                quality="degraded",
                seed=config.seed + index,
            )

            documents.extend(
                [
                    describe_document(
                        clean_scan,
                        root,
                        variant="clean_scan",
                    ),
                    describe_document(
                        degraded_scan,
                        root,
                        variant="degraded_scan",
                    ),
                ]
            )

        entries.append(
            DatasetEntry(
                claim_id=claim.claim_id,
                scenario=claim.scenario,
                ground_truth_path=(
                    ground_truth
                    .relative_to(root)
                    .as_posix()
                ),
                documents=documents,
            )
        )

    blank_form, assignments = (
        prepare_handwritten_assignments(
            root=root,
            config=config,
        )
    )

    manifest = DatasetManifest(
        config=config,
        total_claims=len(claims),
        total_documents=sum(
            len(entry.documents)
            for entry in entries
        ),
        scenario_counts=dict(
            Counter(
                claim.scenario
                for claim in claims
            )
        ),
        accident_counts=dict(
            Counter(
                claim.fields.cause_of_loss
                or "unknown"
                for claim in claims
            )
        ),
        entries=entries,
        blank_form_path=blank_form,
        handwritten_assignments=assignments,
    )

    write_json(
        manifest,
        root / "dataset_manifest.json",
    )

    return manifest

