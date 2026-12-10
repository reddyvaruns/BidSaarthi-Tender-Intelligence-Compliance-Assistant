
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def safe_text(value):

    if value is None:
        return "Not available"

    return escape(str(value))


def generate_eligibility_pdf(result, tender_id):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=28,
        textColor=colors.HexColor("#16345C"),
        alignment=TA_CENTER,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="SectionTitle",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#16345C"),
        spaceBefore=14,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="SmallText",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11
    ))

    styles.add(ParagraphStyle(
        name="CellText",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11
    ))

    story = []

    def paragraph(value):
        return Paragraph(
            safe_text(value),
            styles["CellText"]
        )

    # ======================================
    # REPORT HEADER
    # ======================================

    story.append(Paragraph(
        "BIDSAARTHI",
        styles["ReportTitle"]
    ))

    story.append(Paragraph(
        "Tender Eligibility Assessment Report",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 12))

    # ======================================
    # COMPANY AND TENDER INFORMATION
    # ======================================

    story.append(Paragraph(
        "1. Assessment Information",
        styles["SectionTitle"]
    ))

    information = [
        ["Company ID", result.get("company_id", "Unknown")],
        ["Tender ID", tender_id],
        ["Assessment Status", result.get(
            "overall_status", "Unknown"
        )],
        ["Total Requirements", result.get(
            "total_requirements", 0
        )],
        ["Mandatory Requirements", result.get(
            "mandatory_requirements", 0
        )]
    ]

    info_table = Table(
        [
            [paragraph(row[0]), paragraph(row[1])]
            for row in information
        ],
        colWidths=[55 * mm, 115 * mm]
    )

    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#EAF0F8")),
        ("GRID", (0, 0), (-1, -1), 0.4,
         colors.HexColor("#D5DDE8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(info_table)

    # ======================================
    # SUMMARY
    # ======================================

    story.append(Paragraph(
        "2. Assessment Summary",
        styles["SectionTitle"]
    ))

    summary = [
        ["Qualified", result.get("qualified", 0)],
        ["Not Qualified", result.get("not_qualified", 0)],
        ["Insufficient Evidence",
         result.get("insufficient_evidence", 0)]
    ]

    summary_table = Table(
        [
            [paragraph(row[0]), paragraph(row[1])]
            for row in summary
        ],
        colWidths=[85 * mm, 85 * mm]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1),
         colors.HexColor("#F4F7FB")),
        ("GRID", (0, 0), (-1, -1), 0.4,
         colors.HexColor("#D5DDE8")),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(summary_table)

    # ======================================
    # REQUIREMENT-WISE ASSESSMENT
    # ======================================

    story.append(Paragraph(
        "3. Requirement-wise Summary",
        styles["SectionTitle"]
    ))

    def short(value, limit):

        text = " ".join(str(value or "").split())

        if len(text) <= limit:
            return text

        return text[:limit - 1].rstrip() + "..."

    header_style = ParagraphStyle(
        name="TableHeader",
        parent=styles["CellText"],
        textColor=colors.white,
        fontName="Helvetica-Bold"
    )

    table_rows = [[
        Paragraph("#", header_style),
        Paragraph("Requirement", header_style),
        Paragraph("Type", header_style),
        Paragraph("Status", header_style),
        Paragraph("Evidence / Note", header_style),
        Paragraph("Tender Ref", header_style)
    ]]

    status_colors = {
        "Qualified": colors.HexColor("#E3F4E8"),
        "Not Qualified": colors.HexColor("#FBE4E4"),
        "Insufficient Evidence": colors.HexColor("#FFF3D6")
    }

    row_colors = []

    for index, item in enumerate(
        result.get("requirements", []),
        start=1
    ):

        tender_ref = (
            f"{item.get('tender_source', 'Unknown')}, "
            f"p.{item.get('tender_page', '?')}"
            if item.get("tender_source", "Unknown") != "Unknown"
            else "-"
        )

        table_rows.append([
            paragraph(index),
            paragraph(short(item.get("requirement"), 160)),
            paragraph(
                "Mandatory" if item.get("mandatory") else "Optional"
            ),
            paragraph(item.get("status", "Unknown")),
            paragraph(
                short(item.get("company_evidence"), 110)
                + " - "
                + short(item.get("explanation"), 110)
            ),
            paragraph(tender_ref)
        ])

        row_colors.append((
            "BACKGROUND",
            (3, index), (3, index),
            status_colors.get(
                item.get("status"), colors.white
            )
        ))

    requirement_table = Table(
        table_rows,
        colWidths=[8 * mm, 48 * mm, 21 * mm, 22 * mm, 51 * mm, 20 * mm],
        repeatRows=1
    )

    requirement_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16345C")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5DDE8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 4)
    ] + row_colors))

    story.append(requirement_table)

    # ======================================
    # MISSING EVIDENCE CHECKLIST
    # ======================================

    story.append(Paragraph(
        "4. Missing Evidence Checklist",
        styles["SectionTitle"]
    ))

    missing_items = [
        item for item in result.get("requirements", [])
        if item.get("status") == "Insufficient Evidence"
    ]

    if missing_items:

        for index, item in enumerate(missing_items, 1):

            story.append(Paragraph(
                f"{index}. {safe_text(item.get('requirement'))}",
                styles["BodyText"]
            ))

            story.append(Paragraph(
                "Evidence: "
                + safe_text(item.get("company_evidence")),
                styles["SmallText"]
            ))

            story.append(Spacer(1, 5))

    else:

        story.append(Paragraph(
            "No requirements were classified as "
            "Insufficient Evidence.",
            styles["BodyText"]
        ))

    # ======================================
    # CERTIFICATE VALIDATION
    # ======================================

    story.append(Paragraph(
        "5. Certificate Validation",
        styles["SectionTitle"]
    ))

    certificates = result.get(
        "certificate_validation", []
    )

    if certificates:

        for certificate in certificates:

            story.append(Paragraph(
                f"Certificate: "
                f"{safe_text(certificate.get('certificate'))}",
                styles["BodyText"]
            ))

            story.append(Paragraph(
                f"Status: "
                f"{safe_text(certificate.get('status'))} | "
                f"Expiry: "
                f"{safe_text(certificate.get('expiry_date'))}",
                styles["SmallText"]
            ))

            story.append(Paragraph(
                f"Source: "
                f"{safe_text(certificate.get('source'))} | "
                f"Page: "
                f"{safe_text(certificate.get('page'))}",
                styles["SmallText"]
            ))

            story.append(Spacer(1, 6))

    else:

        story.append(Paragraph(
            "No certificate validation records available.",
            styles["BodyText"]
        ))

    # ======================================
    # CONFLICTING EVIDENCE
    # ======================================

    story.append(Paragraph(
        "6. Conflicting Evidence",
        styles["SectionTitle"]
    ))

    conflicts = result.get(
        "conflicting_evidence", []
    )

    if conflicts:

        for conflict in conflicts:

            story.append(Paragraph(
                f"Field: {safe_text(conflict.get('field'))}",
                styles["BodyText"]
            ))

            story.append(Paragraph(
                f"Reporting Period: "
                f"{safe_text(conflict.get('reporting_period'))}",
                styles["SmallText"]
            ))

            for value in conflict.get(
                "conflicting_values", []
            ):

                story.append(Paragraph(
                    f"Value: {safe_text(value.get('value'))} | "
                    f"Source: {safe_text(value.get('source'))} | "
                    f"Page: {safe_text(value.get('page'))}",
                    styles["SmallText"]
                ))

            story.append(Spacer(1, 8))

    else:

        story.append(Paragraph(
            "No conflicting evidence was detected.",
            styles["BodyText"]
        ))

    # ======================================
    # MANUAL REVIEW WARNING
    # ======================================

    story.append(Paragraph(
        "7. Review Notes",
        styles["SectionTitle"]
    ))

    if result.get("requires_manual_review", False):

        story.append(Paragraph(
            "MANUAL REVIEW REQUIRED. "
            "Some evidence is missing, conflicting "
            "or requires further verification.",
            styles["BodyText"]
        ))

    else:

        story.append(Paragraph(
            "No manual review flag was raised by the "
            "current assessment checks. This does not "
            "constitute independent verification.",
            styles["BodyText"]
        ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "Disclaimer: This report is an AI-assisted "
        "preliminary assessment based on the documents "
        "and evidence retrieved. It is not a legal "
        "determination or a guarantee of tender eligibility. "
        "Verify all original documents and tender conditions "
        "before submission.",
        styles["SmallText"]
    ))

    # ======================================
    # GENERATE PDF
    # ======================================

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()
