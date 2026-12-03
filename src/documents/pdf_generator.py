from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.contracts.document import NormalizedClaimFields
from src.documents.synthetic_data import SyntheticClaim

NAVY = colors.HexColor("#17324D")
LIGHT_BLUE = colors.HexColor("#EDF3F8")
BORDER = colors.HexColor("#C4CDD6")
MUTED = colors.HexColor("#64748B")

SECTIONS = [
    (
        "01. Policy and Claimant Information",
        [
            ("Claim Number", "external_claim_number"),
            ("Policy Number", "policy_number"),
            ("Claimant Name", "claimant_name"),
        ],
    ),
    (
        "02. Vehicle Information",
        [
            ("Vehicle Make", "vehicle_make"),
            ("Vehicle Model", "vehicle_model"),
            ("Manufacturing Year", "vehicle_year"),
            ("Vehicle Color", "vehicle_color"),
            ("Registration Number", "registration_number"),
        ],
    ),
    (
        "03. Accident Information",
        [
            ("Date of Loss", "accident_date"),
            ("Date Reported", "date_reported"),
            ("Accident Location", "accident_location"),
            ("Cause of Loss", "cause_of_loss"),
            ("Description of Loss", "accident_description"),
        ],
    ),
    (
        "04. Financial and Supporting Information",
        [
            ("Claimed Amount", "claimed_amount"),
            ("Currency", "currency"),
            ("Police Report Available", "police_report_available"),
            ("Witness Available", "witness_available"),
            ("Injuries Reported", "injuries_reported"),
        ],
    ),
]


def format_value(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, date):
        return value.strftime("%d/%m/%Y")

    if isinstance(value, float):
        return f"{value:,.2f}"

    return str(value)


def create_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            name="ClaimTitle",
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "subtitle": ParagraphStyle(
            name="ClaimSubtitle",
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "section": ParagraphStyle(
            name="ClaimSection",
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.white,
        ),
        "label": ParagraphStyle(
            name="ClaimLabel",
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=NAVY,
        ),
        "value": ParagraphStyle(
            name="ClaimValue",
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=colors.black,
        ),
        "notice": ParagraphStyle(
            name="ClaimNotice",
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
    }


def build_section(
    title: str,
    field_mapping: list[tuple[str, str]],
    fields: NormalizedClaimFields,
    styles: dict[str, ParagraphStyle],
    width: float,
    blank: bool = False,
) -> Table:
    rows = [
        [
            Paragraph(
                escape(title),
                styles["section"],
            ),
            "",
        ]
    ]

    row_heights = [23]

    for label, field_name in field_mapping:
        value = "" if blank else format_value(getattr(fields, field_name))

        rows.append(
            [
                Paragraph(
                    escape(label),
                    styles["label"],
                ),
                Paragraph(
                    escape(value),
                    styles["value"],
                ),
            ]
        )

        if field_name == "accident_description":
            row_heights.append(60 if blank else None)
        else:
            row_heights.append(25 if blank else None)

    table = Table(
        rows,
        colWidths=[width * 0.38, width * 0.62],
        rowHeights=row_heights,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (1, 0)),
                ("BACKGROUND", (0, 0), (1, 0), NAVY),
                ("BACKGROUND", (0, 1), (0, -1), LIGHT_BLUE),
                ("BACKGROUND", (1, 1), (1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )

    return table


def render_form(
    fields: NormalizedClaimFields,
    output_path: str | Path,
    blank: bool = False,
) -> Path:
    path = Path(output_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Output path must be a PDF")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    styles = create_styles()

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=30,
        bottomMargin=30,
        title="Automotive Insurance - First Notice of Loss",
        author="Synthetic Insurance Claims Project",
    )

    story = [
        Paragraph(
            "AUTO INSURANCE",
            styles["title"],
        ),
        Paragraph(
            "First Notice of Loss (FNOL)",
            styles["subtitle"],
        ),
        Spacer(1, 12),
    ]

    if blank:
        story.extend(
            [
                Paragraph(
                    "Complete all applicable fields. "
                    "Use DD/MM/YYYY for dates and "
                    "Yes or No for supporting information.",
                    styles["value"],
                ),
                Spacer(1, 8),
            ]
        )

    for title, mapping in SECTIONS:
        story.append(
            build_section(
                title=title,
                field_mapping=mapping,
                fields=fields,
                styles=styles,
                width=document.width,
                blank=blank,
            )
        )

        story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "Synthetic insurance document - "
            "For testing purposes only. "
            "Not a valid insurance claim.",
            styles["notice"],
        )
    )

    document.build(story)

    return path


def generate_claim_pdf(
    claim: SyntheticClaim,
    output_path: str | Path,
) -> Path:
    return render_form(
        fields=claim.fields,
        output_path=output_path,
    )


def generate_blank_form(
    output_path: str | Path,
) -> Path:
    return render_form(
        fields=NormalizedClaimFields(),
        output_path=output_path,
        blank=True,
    )
