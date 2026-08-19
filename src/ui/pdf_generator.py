"""
PDF Report Generator proxy for LoanLead AI.
Exposes generate_lead_summary_pdf from src.utils.pdf_generator.
"""

from src.utils.pdf_generator import generate_lead_summary_pdf

__all__ = ["generate_lead_summary_pdf"]
