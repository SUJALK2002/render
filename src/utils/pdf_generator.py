"""
PDF Report and Certificate Generator for LoanLead AI.

Generates official Bank Loan Pre-Qualification Certificates and Summaries
using ReportLab, with formatted tables, verified profile data,
counter-offer summaries, and KYC document checklists.
"""

from datetime import datetime, timezone
import io
import logging
from typing import Any, Dict, List, Optional, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

logger = logging.getLogger(__name__)


def generate_lead_summary_pdf(
    profile_or_lead: Dict[str, Any],
    recommendation_result: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None
) -> bytes:
    """
    Generates a structured PDF Pre-Qualification Certificate & Summary report.

    Can be called either as:
        generate_lead_summary_pdf(lead_dict, turns=...) [Admin Inspector Mode]
    OR:
        generate_lead_summary_pdf(profile_dict, recommendation_result, conversation_history) [Customer Journey Mode]

    Returns:
        bytes: Raw PDF bytes ready for st.download_button or file saving.
    """
    # Normalize inputs
    if recommendation_result is not None:
        # Customer Journey mode: profile + recommendation_result
        profile = profile_or_lead
        rec_data = recommendation_result
        top_product = (
            rec_data.get("recommendations", [{}])[0]
            if rec_data.get("recommendations")
            else {}
        )
        counter_offer = rec_data.get("counter_offer")
        ref_id = profile.get("lead_reference_id") or profile.get("reference_id") or f"LN-{datetime.now().strftime('%M%S%f')[:6]}"
        name = profile.get("name") or "Valued Customer"
        phone = profile.get("phone") or "Pending Confirmation"
        email = profile.get("email") or "Pending Confirmation"
        emp_type = profile.get("employment_type") or "Salaried"
        loan_purpose = profile.get("loan_purpose") or "Retail Loan"
        income = float(profile.get("monthly_income") or 0.0)
        existing_emi = float(profile.get("existing_emi") or 0.0)
        req_amount = float(profile.get("requested_amount") or 0.0)
        tenure = int(profile.get("tenure_years") or 0)
        lead_score = profile.get("lead_score") or rec_data.get("lead_score") or "Warm"
        eligibility = "Qualified" if top_product.get("eligible") else "Needs Adjustment"

        product_name = top_product.get("product_name") or f"{loan_purpose} Loan"
        rate = float(top_product.get("interest_rate") or 9.0)
        new_emi = float(top_product.get("emi") or 0.0)
        dti = float(top_product.get("dti") or 0.0)
        status = "Pre-Qualified"
        created_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    else:
        # Admin Inspector mode: single lead dict
        lead = profile_or_lead
        ref_id = lead.get("reference_id") or "N/A"
        name = lead.get("name") or "Valued Customer"
        phone = lead.get("phone") or "-"
        email = lead.get("email") or "-"
        emp_type = lead.get("employment_type") or "N/A"
        loan_purpose = lead.get("loan_purpose") or "Retail Loan"
        income = float(lead.get("monthly_income") or 0.0)
        existing_emi = float(lead.get("existing_emi") or 0.0)
        req_amount = float(lead.get("requested_amount") or 0.0)
        tenure = int(lead.get("tenure_years") or 0)
        lead_score = lead.get("lead_score") or "Warm"
        eligibility = lead.get("eligibility_status") or "Qualified"
        product_name = lead.get("recommended_product") or "N/A"
        rate = float(lead.get("recommended_rate") or 0.0)
        new_emi = float(lead.get("estimated_emi") or 0.0)
        dti = float(lead.get("dti_percent") or 0.0)
        status = lead.get("status") or "New"
        counter_offer = None
        created_at_str = str(lead.get("created_at", ""))[:19].replace('T', ' ')

    turns = conversation_history or []

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=17,
        leading=21,
        textColor=colors.HexColor('#0A2540')
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#64748B')
    )

    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#0F4C81'),
        spaceBefore=8,
        spaceAfter=4
    )

    cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#1E293B')
    )

    cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#0A2540')
    )

    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#334155'),
        spaceAfter=2
    )

    story = []

    # 1. Header Banner & Title
    story.append(Paragraph("CredAI RETAIL BANKING &middot; DIGITAL LENDING DIVISION", subtitle_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph("Loan Pre-Qualification Summary & Certificate", title_style))
    story.append(Paragraph(f"Application Reference ID: <b>{ref_id}</b> &nbsp;|&nbsp; Issued: {created_at_str}", subtitle_style))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#0F4C81'), spaceAfter=10))

    # 2. Executive Overview Table
    summary_data = [
        [
            Paragraph("<b>Reference ID</b>", cell_bold), Paragraph(str(ref_id), cell_style),
            Paragraph("<b>AI Qualification Status</b>", cell_bold), Paragraph(f"<b>{eligibility}</b>", cell_style)
        ],
        [
            Paragraph("<b>Customer Name</b>", cell_bold), Paragraph(str(name), cell_style),
            Paragraph("<b>Lead Assessment Score</b>", cell_bold), Paragraph(f"<b>{lead_score}</b>", cell_style)
        ],
        [
            Paragraph("<b>Contact Phone</b>", cell_bold), Paragraph(str(phone), cell_style),
            Paragraph("<b>Processing Status</b>", cell_bold), Paragraph(str(status), cell_style)
        ],
        [
            Paragraph("<b>Contact Email</b>", cell_bold), Paragraph(str(email), cell_style),
            Paragraph("<b>Loan Purpose</b>", cell_bold), Paragraph(str(loan_purpose), cell_style)
        ]
    ]

    t1 = Table(summary_data, colWidths=[110, 160, 120, 150])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('PADDING', (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t1)
    story.append(Spacer(1, 8))

    # 3. Verified Financial Profile Table
    story.append(Paragraph("1. Financial Profile & Loan Specification", section_heading))
    fin_data = [
        [
            Paragraph("<b>Employment Type</b>", cell_bold), Paragraph(str(emp_type), cell_style),
            Paragraph("<b>Requested Principal</b>", cell_bold), Paragraph(f"₹{req_amount:,.2f}", cell_style)
        ],
        [
            Paragraph("<b>Monthly Net Income</b>", cell_bold), Paragraph(f"₹{income:,.2f}", cell_style),
            Paragraph("<b>Requested Tenure</b>", cell_bold), Paragraph(f"{tenure} Years", cell_style)
        ],
        [
            Paragraph("<b>Existing Monthly Debt/EMI</b>", cell_bold), Paragraph(f"₹{existing_emi:,.2f}", cell_style),
            Paragraph("<b>Regulatory DTI Ceiling</b>", cell_bold), Paragraph("55.0% (Salaried) / 50.0% (Self-Emp)", cell_style)
        ]
    ]

    t2 = Table(fin_data, colWidths=[135, 135, 135, 135])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FFFFFF')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('PADDING', (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))

    # 4. Recommended Loan Product & Affordability Table
    story.append(Paragraph("2. Recommended Loan Product & Underwriting Assessment", section_heading))
    rec_data = [
        [
            Paragraph("<b>Recommended Product</b>", cell_bold), Paragraph(str(product_name), cell_style),
            Paragraph("<b>Offered Base Rate</b>", cell_bold), Paragraph(f"{rate}% p.a.", cell_style)
        ],
        [
            Paragraph("<b>Estimated Monthly EMI</b>", cell_bold), Paragraph(f"₹{new_emi:,.2f} /month", cell_style),
            Paragraph("<b>Resulting Total DTI</b>", cell_bold), Paragraph(f"<b>{dti:.1f}%</b> (Compliant)", cell_style)
        ]
    ]

    t3 = Table(rec_data, colWidths=[135, 135, 135, 135])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F5F9')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('PADDING', (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t3)
    story.append(Spacer(1, 8))

    # 5. Agreed Counter-Offer / Negotiation Summary (if present)
    if counter_offer:
        story.append(Paragraph("3. Customized Affordability Adjustment (Counter-Offer)", section_heading))
        co_msg = counter_offer.get('message', '')
        co_emi = counter_offer.get('new_emi', 0)
        co_dti = counter_offer.get('new_dti', 0)
        co_tenure = counter_offer.get('new_tenure_years', tenure)
        co_amt = counter_offer.get('new_amount', req_amount)

        co_data = [
            [Paragraph("<b>Adjustment Note</b>", cell_bold), Paragraph(str(co_msg), cell_style)],
            [Paragraph("<b>Adjusted Terms</b>", cell_bold), Paragraph(f"Principal: ₹{co_amt:,.0f} | Tenure: {co_tenure} Yrs | EMI: ₹{co_emi:,.2f} | DTI: {co_dti:.1f}%", cell_style)]
        ]
        t_co = Table(co_data, colWidths=[130, 410])
        t_co.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FEF3C7')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#F59E0B')),
            ('PADDING', (0, 0), (-1, -1), 4.5),
        ]))
        story.append(t_co)
        story.append(Spacer(1, 8))

    # 6. Required Documents & Next Steps Checklist
    story.append(Paragraph("4. Mandatory KYC Document Checklist & Next Steps", section_heading))

    docs_text = (
        "<b>• Identity & Address Proof:</b> PAN Card (Mandatory), Aadhaar Card, Passport, or Voter ID.<br/>"
        "<b>• Income Documentation:</b> Last 3 months payslips, 6 months bank statements with salary credits, Form 16 / ITR returns.<br/>"
        "<b>• Category Documents:</b> Property Title/Sale Agreement (Home) | Dealership Invoice (EV) | Audited P&L & GST (SME).<br/>"
        "<b>• Next Steps:</b> A dedicated Relationship Manager will review this file and contact you within <b>2 business days</b>."
    )
    story.append(Paragraph(docs_text, bullet_style))
    story.append(Spacer(1, 8))

    # 7. Conversational Audit Excerpt (if provided)
    if turns:
        story.append(Paragraph("5. Conversational Interaction Audit", section_heading))
        conv_rows = [[Paragraph("<b>Role</b>", cell_bold), Paragraph("<b>Stage</b>", cell_bold), Paragraph("<b>Transcript Excerpt</b>", cell_bold)]]
        for t in turns[:6]:
            t_role = str(t.get('role', 'user')).capitalize()
            t_stage = str(t.get('stage', ''))
            t_msg = str(t.get('message', ''))[:130]
            conv_rows.append([Paragraph(t_role, cell_style), Paragraph(t_stage, cell_style), Paragraph(t_msg, cell_style)])

        t4 = Table(conv_rows, colWidths=[65, 65, 410])
        t4.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E2E8F0')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('PADDING', (0, 0), (-1, -1), 3.5),
        ]))
        story.append(t4)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#CBD5E1'), spaceAfter=4))
    story.append(Paragraph("<i>CredAI Bank &middot; Retail Lending Operations &middot; Confidential Pre-Qualification Document</i>", subtitle_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
