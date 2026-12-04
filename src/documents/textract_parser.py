from typing import Literal

from pydantic import Field

from src.contracts.common import (
    ConfidenceScore,
    ContractModel,
)

ExtractionSource = Literal["form", "query"]


class ExtractedField(ContractModel):
    field_name: str
    value: str
    confidence: ConfidenceScore | None = None
    source: ExtractionSource
    page: int = Field(default=1, ge=1)
    block_id: str | None = None


class ParsedTextractResult(ContractModel):
    form_fields: list[ExtractedField] = Field(default_factory=list)

    query_fields: list[ExtractedField] = Field(default_factory=list)

    raw_text: str = ""

    page_count: int = Field(default=0, ge=0)

    unanswered_queries: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)

    @property
    def all_fields(self) -> list[ExtractedField]:
        return self.form_fields + self.query_fields


def normalize_confidence(
    value: float | int | None,
) -> float | None:
    if value is None:
        return None

    if not 0 <= value <= 100:
        raise ValueError("Textract confidence must be between 0 and 100")

    return value / 100


def build_block_index(
    blocks: list[dict],
) -> dict[str, dict]:
    return {block["Id"]: block for block in blocks if block.get("Id")}


def get_relationship_ids(
    block: dict,
    relationship_type: str,
) -> list[str]:
    ids = []

    for relationship in block.get("Relationships", []):
        if relationship.get("Type") == relationship_type:
            ids.extend(relationship.get("Ids", []))

    return ids


def extract_block_text(
    block: dict,
    block_index: dict[str, dict],
) -> str:
    parts = []

    child_ids = get_relationship_ids(
        block,
        "CHILD",
    )

    for child_id in child_ids:
        child = block_index.get(child_id)

        if child is None:
            continue

        block_type = child.get("BlockType")

        if block_type == "WORD":
            text = child.get("Text", "").strip()

            if text:
                parts.append(text)

        elif block_type == "SELECTION_ELEMENT":
            status = child.get("SelectionStatus")

            if status == "SELECTED":
                parts.append("SELECTED")

            elif status == "NOT_SELECTED":
                parts.append("NOT_SELECTED")

    return " ".join(parts)


def extract_form_fields(
    blocks: list[dict],
    block_index: dict[str, dict],
    warnings: list[str],
) -> list[ExtractedField]:
    fields = []

    for block in blocks:
        if block.get("BlockType") != "KEY_VALUE_SET":
            continue

        if "KEY" not in block.get("EntityTypes", []):
            continue

        key_text = extract_block_text(
            block,
            block_index,
        )

        if not key_text:
            continue

        value_ids = get_relationship_ids(
            block,
            "VALUE",
        )

        for value_id in value_ids:
            value_block = block_index.get(value_id)

            if value_block is None:
                warnings.append(f"Missing VALUE block: {value_id}")
                continue

            value_text = extract_block_text(
                value_block,
                block_index,
            )

            if not value_text:
                continue

            fields.append(
                ExtractedField(
                    field_name=key_text,
                    value=value_text,
                    confidence=normalize_confidence(value_block.get("Confidence")),
                    source="form",
                    page=value_block.get(
                        "Page",
                        block.get("Page", 1),
                    ),
                    block_id=value_id,
                )
            )

    return fields


def extract_query_fields(
    blocks: list[dict],
    block_index: dict[str, dict],
    warnings: list[str],
) -> tuple[list[ExtractedField], list[str]]:
    fields = []
    unanswered = []

    for block in blocks:
        if block.get("BlockType") != "QUERY":
            continue

        query = block.get("Query", {})

        alias = query.get("Alias")

        if not alias:
            warnings.append("Encountered QUERY block without alias")
            continue

        answer_ids = get_relationship_ids(
            block,
            "ANSWER",
        )

        found_answer = False

        for answer_id in answer_ids:
            answer = block_index.get(answer_id)

            if answer is None:
                warnings.append(f"Missing ANSWER block: {answer_id}")
                continue

            if answer.get("BlockType") != "QUERY_RESULT":
                warnings.append(f"Invalid ANSWER block: {answer_id}")
                continue

            text = answer.get("Text", "").strip()

            if not text:
                continue

            fields.append(
                ExtractedField(
                    field_name=alias,
                    value=text,
                    confidence=normalize_confidence(answer.get("Confidence")),
                    source="query",
                    page=answer.get(
                        "Page",
                        block.get("Page", 1),
                    ),
                    block_id=answer_id,
                )
            )

            found_answer = True

        if not found_answer:
            unanswered.append(alias)

    return fields, unanswered


def parse_textract_response(
    responses: dict | list[dict],
) -> ParsedTextractResult:
    if isinstance(responses, dict):
        responses = [responses]

    blocks = []
    warnings = []
    page_count = 0

    for response in responses:
        status = response.get("JobStatus")

        if status is not None and status not in (
            "SUCCEEDED",
            "PARTIAL_SUCCESS",
        ):
            raise ValueError(f"Cannot parse Textract job with status: {status}")

        if status == "PARTIAL_SUCCESS":
            warnings.append("Textract returned PARTIAL_SUCCESS")

        blocks.extend(response.get("Blocks", []))

        page_count = max(
            page_count,
            response.get("DocumentMetadata", {}).get("Pages", 0),
        )

        for warning in response.get("Warnings", []):
            warnings.append(f"Textract warning: {warning}")

    if responses and responses[-1].get("NextToken"):
        warnings.append("Textract response pagination is incomplete")

    block_index = build_block_index(blocks)

    form_fields = extract_form_fields(
        blocks,
        block_index,
        warnings,
    )

    query_fields, unanswered = extract_query_fields(
        blocks,
        block_index,
        warnings,
    )

    lines = [
        block.get("Text", "")
        for block in blocks
        if block.get("BlockType") == "LINE" and block.get("Text")
    ]

    page_count = max(
        page_count,
        max(
            (block.get("Page", 0) for block in blocks),
            default=0,
        ),
    )

    return ParsedTextractResult(
        form_fields=form_fields,
        query_fields=query_fields,
        raw_text="\n".join(lines),
        page_count=page_count,
        unanswered_queries=list(dict.fromkeys(unanswered)),
        warnings=list(dict.fromkeys(warnings)),
    )
