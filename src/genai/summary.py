from collections import Counter

from src.contracts.decision import ClaimDecision
from src.contracts.document import DocumentResult
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult


def format_score(value: float | None) -> str:
    if value is None:
        return "Unavailable"

    return f"{value:.2f}"


def generate_claim_summary(
    decision: ClaimDecision,
    document: DocumentResult | None = None,
    vision: VisionResult | None = None,
    scoring: ScoringResult | None = None,
) -> str:
    """Generate a deterministic summary from claim evidence."""

    for result in (document, vision, scoring):
        if result is not None:
            if result.claim_id != decision.claim_id:
                raise ValueError("Processing result belongs to a different claim")

    sections = [
        f"Claim: {decision.claim_id}",
        "",
        "DOCUMENT INFORMATION",
    ]

    if document is None:
        sections.append("Document results unavailable.")

    else:
        fields = document.fields

        sections.extend(
            [
                f"Processing status: {document.status.value}",
                f"Policy: {fields.policy_number or 'Unavailable'}",
                f"Vehicle: {fields.vehicle_make or 'Unknown'} "
                f"{fields.vehicle_model or 'Unknown'}",
                f"Accident date: {fields.accident_date or 'Unavailable'}",
                f"Cause of loss: {fields.cause_of_loss or 'Unavailable'}",
                f"Description: {fields.accident_description or 'Unavailable'}",
            ]
        )

        if fields.claimed_amount is not None:
            currency = fields.currency or "(currency unavailable)"

            sections.append(f"Claimed amount: {fields.claimed_amount:,.2f} {currency}")

        else:
            sections.append("Claimed amount: Unavailable")

        sections.append(
            f"Document confidence: {format_score(document.overall_confidence)}"
        )

        if document.missing_fields:
            sections.append(
                "Missing fields: " + ", ".join(sorted(document.missing_fields))
            )

        if document.warnings:
            sections.append("Document warnings: " + "; ".join(document.warnings))

    sections.extend(["", "VISUAL DAMAGE ANALYSIS"])

    if vision is None:
        sections.append("Vision results unavailable.")

    else:
        detections = Counter(
            detection.damage_type.value
            for image in vision.images
            for detection in image.detections
        )

        sections.extend(
            [
                f"Processing status: {vision.status.value}",
                f"Model version: {vision.model_version}",
                f"Image results: {len(vision.images)}",
                f"Vision confidence: {format_score(vision.overall_confidence)}",
            ]
        )

        if detections:
            for damage_type, count in sorted(detections.items()):
                sections.append(
                    f"- {damage_type.replace('_', ' ')}: {count} detection(s)"
                )

        else:
            sections.append("No damage detections returned.")

        if vision.warnings:
            sections.append("Vision warnings: " + "; ".join(vision.warnings))

        for index, image in enumerate(vision.images, start=1):
            if image.warnings:
                sections.append(f"Image {index} warnings: " + "; ".join(image.warnings))

    sections.extend(
        [
            "",
            "RISK ASSESSMENT",
            f"Fraud risk score: {format_score(decision.fraud_score)}",
            f"Severity score: {format_score(decision.severity_score)}",
        ]
    )

    if scoring is not None:
        sections.append(f"Scoring status: {scoring.status.value}")

        if scoring.severity is not None:
            sections.append(f"Severity level: {scoring.severity.level.value}")

        if scoring.duplicate_image_detected is True:
            duplicate_status = "Detected"

        elif scoring.duplicate_image_detected is False:
            duplicate_status = "Not detected"

        else:
            duplicate_status = "Unavailable"

        sections.append(f"Duplicate image check: {duplicate_status}")

        if scoring.fraud is not None:
            for factor in scoring.fraud.risk_factors:
                sections.append(f"Risk factor: {factor}")

        if scoring.warnings:
            sections.append("Scoring warnings: " + "; ".join(scoring.warnings))

    else:
        sections.append("Detailed scoring results unavailable.")

    sections.extend(
        [
            "",
            "ROUTING DECISION",
            f"Decision: {decision.decision.value}",
            f"Policy version: {decision.policy_version}",
            f"Explanation: {decision.explanation}",
            "Reasons:",
        ]
    )

    for reason in decision.reasons:
        sections.append(f"- {reason.value.replace('_', ' ')}")

    return "\n".join(sections)
