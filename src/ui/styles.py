"""
CSS Styles and Theme Utilities for LoanLead AI.
Provides a modern, high-trust banking visual aesthetic.
"""

import streamlit as st


def inject_custom_css() -> None:
    """
    Injects custom styles, modern typography, glassmorphism badges,
    and responsive card styling into the Streamlit app.
    """
    custom_css = """
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            letter-spacing: -0.02em;
        }

        /* Brand Accent Headers */
        .brand-header {
            background: linear-gradient(135deg, #0A2540 0%, #0F4C81 100%);
            color: #FFFFFF;
            padding: 1.5rem 2rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.12);
        }
        .brand-header h1 {
            color: #FFFFFF;
            margin: 0;
            font-size: 1.8rem;
            font-weight: 700;
        }
        .brand-header p {
            color: #E2E8F0;
            margin: 0.3rem 0 0 0;
            font-size: 0.95rem;
        }

        /* Product Card Styling */
        .product-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .product-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(0,0,0,0.08);
        }
        .product-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0A2540;
            margin-bottom: 0.5rem;
        }

        /* Eligibility Badges */
        .badge-qualified {
            background-color: #E8F5E9;
            color: #2E7D32;
            padding: 0.25rem 0.65rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
        }
        .badge-adjustment {
            background-color: #FFF3E0;
            color: #E65100;
            padding: 0.25rem 0.65rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
        }

        /* Counter Offer Callout Box */
        .counter-offer-box {
            background: linear-gradient(135deg, #FFF8E1 0%, #FFECB3 100%);
            border-left: 5px solid #FFA000;
            border-radius: 8px;
            padding: 1.25rem 1.5rem;
            margin: 1rem 0;
            color: #3E2723;
        }
        .counter-offer-box h4 {
            color: #E65100;
            margin-top: 0;
            font-size: 1.1rem;
        }

        /* Success Lead Reference Box */
        .lead-success-card {
            background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%);
            border: 1px solid #81C784;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1.5rem 0;
            color: #1B5E20;
            box-shadow: 0 4px 12px rgba(46, 125, 50, 0.1);
        }
        .lead-ref-number {
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            color: #1B5E20;
            font-family: monospace;
        }

        /* Sidebar Profile Checklist */
        .profile-checklist-item {
            padding: 0.35rem 0;
            font-size: 0.9rem;
            color: #334155;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .check-done {
            color: #2E7D32;
            font-weight: 600;
        }
        .check-pending {
            color: #94A3B8;
        }

        /* Metric Highlights */
        .metric-value {
            font-size: 1.3rem;
            font-weight: 700;
            color: #0F4C81;
        }
        .metric-label {
            font-size: 0.8rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def apply_custom_styles() -> None:
    """Backwards-compatible alias for inject_custom_css."""
    inject_custom_css()
