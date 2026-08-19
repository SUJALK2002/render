"""
Reusable UI Components for LoanLead AI Streamlit Application.
"""

from typing import Any, Callable, Dict, List, Optional
import pandas as pd
import streamlit as st

from src.ai_engine.profile_extractor import profile_completeness
from src.ai_engine.voice_handler import text_to_speech
from src.config import DTI_THRESHOLD


def render_header(title: str = "LoanLead AI", subtitle: str = "Intelligent AI-Powered Loan Assistant") -> None:
    """
    Renders the modern bank branding hero banner.
    """
    st.markdown(
        f"""
        <div class="brand-header">
            <h1>🏦 {title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_chat_panel(chat_history: List[Dict[str, str]], enable_voice: bool = False) -> None:
    """
    Renders conversational turns from chat_history using native Streamlit chat elements.
    Optionally generates and plays audio for the latest assistant message when voice mode is active.
    """
    for idx, msg in enumerate(chat_history):
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role, avatar="🧑‍💼" if role == "assistant" else "👤"):
            st.markdown(content)
            # If voice mode enabled and this is the latest assistant response, synthesize speech
            if enable_voice and role == "assistant" and idx == len(chat_history) - 1:
                try:
                    audio_data = text_to_speech(content)
                    if audio_data:
                        st.audio(audio_data, format="audio/mp3")
                except Exception:
                    pass


def render_profile_sidebar(profile: Dict[str, Any]) -> None:
    """
    Renders the sleek, live customer qualification checklist, progress bar,
    and real-time affordability calculations in the sidebar.
    """
    st.sidebar.markdown("### 📋 Your Financial Profile")

    completeness = profile_completeness(profile)
    filled_count = sum(1 for is_filled in completeness.values() if is_filled)
    total_fields = len(completeness)
    progress_val = filled_count / total_fields
    pct_int = int(progress_val * 100)

    # Visual Progress Bar
    st.sidebar.progress(progress_val, text=f"Profile: {pct_int}% Complete ({filled_count}/{total_fields})")

    # Field-by-field status indicators
    field_display = [
        ("loan_purpose", "Loan Category", f"{profile.get('loan_purpose')}" if profile.get('loan_purpose') else None),
        ("monthly_income", "Monthly Income", f"₹{float(profile['monthly_income']):,.0f}" if profile.get("monthly_income") is not None and float(profile.get("monthly_income", 0)) > 0 else None),
        ("existing_emi", "Existing Monthly EMI", f"₹{float(profile['existing_emi']):,.0f}" if profile.get("existing_emi") is not None and profile.get("existing_emi") != "" else None),
        ("employment_type", "Employment Type", profile.get("employment_type")),
        ("requested_amount", "Requested Principal", f"₹{float(profile['requested_amount']):,.0f}" if profile.get("requested_amount") is not None and float(profile.get("requested_amount", 0)) > 0 else None),
        ("tenure_years", "Preferred Tenure", f"{profile.get('tenure_years')} Years" if profile.get('tenure_years') else None),
    ]

    for key, label, val in field_display:
        if val:
            st.sidebar.markdown(f"- **{label}**: <span style='color: #10B981;'>✓ {val}</span>", unsafe_allow_html=True)
        else:
            st.sidebar.markdown(f"- **{label}**: <span style='color: #94A3B8;'>Pending ○</span>", unsafe_allow_html=True)

    # Live Real-Time Affordability Capacity Metrics
    income_val = float(profile.get("monthly_income") or 0.0)
    emi_val = float(profile.get("existing_emi") or 0.0)

    if income_val > 0:
        max_allowed_debt = income_val * float(DTI_THRESHOLD)
        remaining_capacity = max(0.0, max_allowed_debt - emi_val)

        st.sidebar.markdown("---")
        st.sidebar.markdown("#### 💳 Real-Time Affordability")
        st.sidebar.markdown(
            f"""
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:0.8rem; font-size:0.85rem;">
                <div style="margin-bottom:0.3rem;"><strong>Net Monthly Income:</strong> ₹{income_val:,.0f}</div>
                <div style="margin-bottom:0.3rem;"><strong>Existing Debt Obligations:</strong> ₹{emi_val:,.0f}</div>
                <div style="margin-bottom:0.3rem; color:#0F4C81;"><strong>Remaining Monthly Capacity:</strong> ₹{remaining_capacity:,.0f}/mo</div>
                <div style="font-size:0.75rem; color:#64748B;">*Based on maximum {float(DTI_THRESHOLD)*100:.0f}% regulatory DTI ceiling</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Optional contact information display
    if profile.get("name") or profile.get("phone") or profile.get("email"):
        st.sidebar.markdown("---")
        with st.sidebar.expander("👤 Contact Details", expanded=False):
            if profile.get("name"):
                st.markdown(f"- **Name**: `{profile['name']}`")
            if profile.get("phone"):
                st.markdown(f"- **Phone**: `{profile['phone']}`")
            if profile.get("email"):
                st.markdown(f"- **Email**: `{profile['email']}`")


def render_recommendation_cards(
    recommendation_result: Dict[str, Any],
    on_select_option: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_trigger_negotiation: Optional[Callable[[str], None]] = None
) -> None:
    """
    Renders Top-4 matched loan product cards, interactive negotiation triggers,
    pre-approved counter-offer packages ("Offer-on-Offer"), and side-by-side comparison.
    """
    if not recommendation_result:
        st.info("No recommendation generated yet. Please provide your loan requirements.")
        return

    recommendations = recommendation_result.get("recommendations", [])
    counter_offer = recommendation_result.get("counter_offer")
    negotiation_packages = recommendation_result.get("negotiation_packages", [])
    lead_score = recommendation_result.get("lead_score", "Warm")

    st.markdown("## 🎯 Top-4 Matched Loan Recommendations")
    st.caption("Algorithmically ranked using our Customer Affordability & Bank Value Matrix:")

    if not recommendations:
        st.info("No matching loan products found. Please adjust your criteria.")
        return

    score_badges = {
        "Hot": "<span style='background-color: #FFEBEE; color: #C62828; padding: 0.25rem 0.65rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700;'>🔥 Hot Lead</span>",
        "Warm": "<span style='background-color: #FFF8E1; color: #F57F17; padding: 0.25rem 0.65rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700;'>🟡 Warm Lead</span>",
        "Cold": "<span style='background-color: #E3F2FD; color: #1565C0; padding: 0.25rem 0.65rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700;'>❄️ Cold Lead</span>",
    }
    score_badge_html = score_badges.get(lead_score, score_badges["Warm"])

    # Render primary recommendation cards (Top 4)
    for idx, prod in enumerate(recommendations[:4], 1):
        is_eligible = prod.get("eligible", False)
        status_badge_html = (
            "<span class='badge-qualified'>✓ Pre-Qualified</span>"
            if is_eligible else
            "<span class='badge-adjustment'>⚠ Needs Affordability Adjustment</span>"
        )
        sub_type = prod.get("sub_type_name") or prod.get("sub_type") or prod.get("category")
        target_aud = prod.get("target_audience") or "General"
        rate_type = prod.get("rate_type", "Fixed")
        mora_allowed = prod.get("moratorium_allowed", False)
        mora_details = prod.get("moratorium_details", "")
        collateral = prod.get("collateral_required", False)

        with st.container():
            st.markdown(
                f"""
                <div class="product-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span class="product-title">Option {idx}: {prod.get('product_name')}</span>
                            <span style="font-size:0.8rem; color:#64748B; margin-left:0.5rem;">({prod.get('category')} &middot; {sub_type} | Target: <em>{target_aud}</em>)</span>
                        </div>
                        <div>
                            {score_badge_html} &nbsp; {status_badge_html}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Metric Columns
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Interest Rate", f"{prod.get('interest_rate')}% p.a. ({rate_type})")
            with c2:
                st.metric("Estimated EMI", f"₹{prod.get('emi', 0):,.2f} /mo")
            with c3:
                st.metric("Debt-to-Income (DTI)", f"{prod.get('dti')}% (Cap: {prod.get('max_dti_limit', 55):.0f}%)")
            with c4:
                sec_badge = "🔒 Secured" if collateral else "🔓 100% Unsecured"
                st.metric("Security & Term", f"{prod.get('effective_tenure', prod.get('max_tenure_years'))} Yrs &middot; {sec_badge}")

            # Moratorium & Feature Highlights
            if mora_allowed and mora_details:
                st.markdown(f"<div style='font-size:0.8rem; color:#1E40AF; background:#EFF6FF; padding:0.3rem 0.6rem; border-radius:4px; margin-bottom:0.4rem;'>⏳ <strong>Moratorium Period Included</strong>: {mora_details}</div>", unsafe_allow_html=True)

            # Explanation Text
            if prod.get("explanation"):
                st.info(f"💡 **Advisor Note**: {prod['explanation']}")

            if prod.get("reasons_failed"):
                with st.expander("View Eligibility Details", expanded=False):
                    for reason in prod["reasons_failed"]:
                        st.warning(f"• {reason}")

    # Persistent Negotiation Packages Section ("Offer-on-Offer")
    if negotiation_packages:
        st.markdown("---")
        with st.expander("🤝 Looking to Negotiate? View Pre-Approved Alternative Packages ('Offer-on-Offer')", expanded=True):
            st.caption("We believe in finding terms that suit your monthly budget. Choose an alternative package below to discuss with the AI advisor:")
            pkg_cols = st.columns(len(negotiation_packages[:3]))
            for p_idx, pkg in enumerate(negotiation_packages[:3]):
                with pkg_cols[p_idx]:
                    st.markdown(
                        f"""
                        <div style="background:#FEF3C7; border:1px solid #F59E0B; border-radius:8px; padding:0.8rem; height:100%;">
                            <div style="font-weight:700; color:#92400E; font-size:0.9rem;">{pkg['title']}</div>
                            <div style="font-size:1.15rem; font-weight:800; color:#B45309; margin:0.3rem 0;">₹{pkg['emi']:,.2f} /mo</div>
                            <div style="font-size:0.8rem; color:#78350F;">Rate: <strong>{pkg['interest_rate']}%</strong> | Tenure: <strong>{pkg['tenure_years']} Yrs</strong></div>
                            <div style="font-size:0.75rem; color:#6B7280; margin-top:0.4rem;">{pkg['description']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

    # Render Counter-Offer Callout if present
    if counter_offer:
        st.markdown(
            f"""
            <div class="counter-offer-box">
                <h4>✨ Recommended Affordability Adjustment (Counter-Offer)</h4>
                <p><strong>{counter_offer.get('message', '')}</strong></p>
                <div style="display: flex; gap: 2rem; margin-top: 0.5rem;">
                    <div><strong>Adjusted EMI:</strong> ₹{counter_offer.get('new_emi', 0):,.2f}/mo</div>
                    <div><strong>New DTI Ratio:</strong> {counter_offer.get('new_dti')}% (Eligible)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Side-by-side comparison table
    st.markdown("### 📊 Side-by-Side Product Comparison (Top 4)")
    table_data = []
    for p in recommendations[:4]:
        table_data.append({
            "Product": p.get("product_name"),
            "Category": p.get("category"),
            "Variant / Sub-Type": p.get("sub_type_name") or p.get("sub_type", "-"),
            "Rate": f"{p.get('interest_rate')}% ({p.get('rate_type', 'Fixed')})",
            "Monthly EMI": f"₹{p.get('emi', 0):,.2f}",
            "Total DTI": f"{p.get('dti')}%",
            "Security": "Secured" if p.get("collateral_required") else "Unsecured",
            "Eligibility": "Qualified" if p.get("eligible") else "Needs Adjustment"
        })

    if table_data:
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_sources_expander(sources: List[str]) -> None:
    """
    Renders an expander listing policy sections used to ground conversational responses.
    """
    if sources:
        with st.expander("📚 Verified Bank Policy Sources (Grounding)", expanded=False):
            st.caption("The AI advisor referenced these official bank policy sections:")
            for src in sources:
                st.markdown(f"- **{src}**")
