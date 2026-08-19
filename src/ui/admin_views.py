"""
Marketing and Executive Admin Dashboard Views for LoanLead AI.
Reads exclusively from SQLite db_handler to display telemetry, KPIs, lead tables, transcripts,
PII compliance audit logs, dynamic bank policy management (CRUD), and downloadable PDF reports.
Strictly isolated for authenticated bank administrators with a full interactive Admin Sidebar.
"""

import json
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from src.ai_engine import pii_masker
from src.database import db_handler
from src.ui.components import render_header
from src.utils.pdf_generator import generate_lead_summary_pdf


def format_currency_inr(val: float) -> str:
    """Formats numeric amounts into Indian numbering (Crores / Lakhs / Thousands)."""
    if val >= 10000000:
        return f"₹{val/10000000:.2f} Cr"
    elif val >= 100000:
        return f"₹{val/100000:.2f} L"
    else:
        return f"₹{val:,.0f}"


def render_admin_sidebar(user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Renders a feature-rich, dedicated Admin Sidebar for the executive portal.
    Includes admin profile, view navigation, quick telemetry snapshot,
    lead filtering controls, database seeding actions, and logout.
    """
    user_name = (user.get("full_name") or user.get("username") or "Administrator") if user else "Administrator"
    user_id = user.get("user_id", "ADM-001") if user else "ADM-001"
    role = (user.get("role") or "admin").capitalize()

    # 1. Admin Profile Header
    st.sidebar.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #0A2540 0%, #0F4C81 100%); padding: 1rem; border-radius: 10px; color: white; margin-bottom: 1rem;">
            <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: #93C5FD;">Executive Portal</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #FFFFFF; margin-top: 0.2rem;">🛡️ {user_name}</div>
            <div style="font-size: 0.75rem; color: #E2E8F0; margin-top: 0.2rem;">Role: <strong>{role}</strong> &middot; <code>{user_id}</code></div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 2. View Navigation
    st.sidebar.markdown("### 🧭 Navigation")
    admin_view = st.sidebar.radio(
        "Select Portal Module:",
        options=[
            "📊 Executive Overview & KPIs",
            "📋 Inbound Leads & CRM Sync",
            "⚙️ Dynamic Policy Engine",
            "🏷️ Loan Products Catalog (80 Products)",
            "🛡️ PII & Compliance Audit Log"
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    # 3. Quick Telemetry Snapshot in Sidebar
    try:
        kpis = db_handler.get_lead_kpis()
    except Exception:
        kpis = {"total_leads": 0, "prequalified_leads": 0, "total_requested_volume": 0.0, "hot_leads": 0}

    total_leads = kpis.get("total_leads", 0)
    hot_leads = kpis.get("hot_leads", 0)
    vol_str = format_currency_inr(kpis.get("total_requested_volume", 0.0))

    st.sidebar.markdown("### ⚡ Telemetry Snapshot")
    s_col1, s_col2 = st.sidebar.columns(2)
    with s_col1:
        st.metric("Total Leads", f"{total_leads}")
    with s_col2:
        st.metric("Hot Leads", f"{hot_leads} 🔥")
    st.sidebar.caption(f"💰 Total Requested Volume: **{vol_str}**")

    st.sidebar.markdown("---")

    # 4. Lead Filters (Rendered in Sidebar for instant access)
    st.sidebar.markdown("### 🔍 Lead Filters")
    all_categories = [
        "Personal Loan", "Home Loan", "Education Loan", "Vehicle Loan",
        "Business Loan", "Gold Loan", "Loan Against Property", "Special / Micro-Loan"
    ]
    selected_statuses = st.sidebar.multiselect(
        "Lead Status",
        options=["New", "Contacted", "Converted", "Rejected"],
        default=[]
    )
    selected_purposes = st.sidebar.multiselect(
        "Loan Category",
        options=all_categories,
        default=[]
    )
    income_range = st.sidebar.slider(
        "Monthly Income (₹)",
        min_value=0,
        max_value=300000,
        value=(0, 300000),
        step=10000
    )

    st.sidebar.markdown("---")

    # 5. Database & Catalog Quick Tools
    st.sidebar.markdown("### ⚙️ Database & Catalog")
    try:
        catalog_count = len(db_handler.get_all_loan_products())
    except Exception:
        catalog_count = 80

    st.sidebar.caption(f"📦 Active Catalog: **{catalog_count} Products** in SQLite")

    if st.sidebar.button("🔄 Reseed Catalog (80 Products)", use_container_width=True, help="Force reload all 80 synthetic loan products into SQLite."):
        reseeded = db_handler.seed_catalog_from_json(force_reseed=True)
        st.sidebar.success(f"Reseeded {reseeded} products!")
        st.rerun()

    # 6. Admin Sign Out
    st.sidebar.markdown("---")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True, key="admin_sidebar_logout"):
        st.session_state.authenticated = False
        st.session_state.user = None
        st.session_state.user_role = None
        st.rerun()

    return {
        "selected_view": admin_view,
        "filters": {
            "status": selected_statuses if selected_statuses else None,
            "loan_purpose": selected_purposes if selected_purposes else None,
            "min_income": income_range[0] if income_range[0] > 0 else None,
            "max_income": income_range[1] if income_range[1] < 300000 else None,
        }
    }


def render_kpi_cards() -> None:
    """
    Fetches and displays executive telemetry metrics, qualification breakdown, and conversion rates from SQLite.
    """
    try:
        kpis = db_handler.get_lead_kpis()
    except Exception as e:
        st.error(f"Error fetching KPIs: {e}")
        kpis = {
            "total_leads": 0, "prequalified_leads": 0, "total_requested_volume": 0.0,
            "hot_leads": 0, "warm_leads": 0, "cold_leads": 0, "conversion_rate": 0.0, "prequal_rate": 0.0
        }

    total_leads = kpis.get("total_leads", 0)
    prequalified = kpis.get("prequalified_leads", 0)
    volume = kpis.get("total_requested_volume", 0.0)
    hot_leads = kpis.get("hot_leads", 0)
    warm_leads = kpis.get("warm_leads", 0)
    cold_leads = kpis.get("cold_leads", 0)
    conv_rate = kpis.get("conversion_rate", 0.0)
    prequal_rate = kpis.get("prequal_rate", 0.0)

    st.markdown("### 📈 Executive Telemetry & Lead Funnel")

    # Top Row: Inbound, Volume, Pre-Qual Rate, Conversion Rate
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Inbound Leads", f"{total_leads}")
    with c2:
        st.metric("Pre-Qualified Volume", format_currency_inr(volume))
    with c3:
        st.metric("Pre-Qualification Rate", f"{prequal_rate:.1f}%", f"{prequalified} Qualified")
    with c4:
        st.metric("Lead Retention / Conversion", f"{conv_rate:.1f}%")

    # Bottom Row: Lead Qualification Breakdown
    st.markdown("#### 🎯 Lead Qualification Breakdown")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            f"""
            <div style="background:#FFEBEE; border:1px solid #FFCDD2; border-radius:10px; padding:0.8rem 1rem; text-align:center;">
                <div style="font-size:0.85rem; font-weight:700; color:#C62828;">🔥 HOT LEADS</div>
                <div style="font-size:1.6rem; font-weight:800; color:#B71C1C;">{hot_leads}</div>
                <div style="font-size:0.75rem; color:#64748B;">High Intent & Low DTI (&lt;40%)</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with s2:
        st.markdown(
            f"""
            <div style="background:#FFF8E1; border:1px solid #FFE082; border-radius:10px; padding:0.8rem 1rem; text-align:center;">
                <div style="font-size:0.85rem; font-weight:700; color:#F57F17;">🟡 WARM LEADS</div>
                <div style="font-size:1.6rem; font-weight:800; color:#E65100;">{warm_leads}</div>
                <div style="font-size:0.75rem; color:#64748B;">Qualified (DTI 40-55%) / In-Progress</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with s3:
        st.markdown(
            f"""
            <div style="background:#E3F2FD; border:1px solid #BBDEFB; border-radius:10px; padding:0.8rem 1rem; text-align:center;">
                <div style="font-size:0.85rem; font-weight:700; color:#1565C0;">❄️ COLD LEADS</div>
                <div style="font-size:1.6rem; font-weight:800; color:#0D47A1;">{cold_leads}</div>
                <div style="font-size:0.75rem; color:#64748B;">Needs Affordability Adjustment</div>
            </div>
            """,
            unsafe_allow_html=True
        )


def render_lead_table(leads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Renders a sortable, searchable lead table with lead scores and CSV export.
    Returns the filtered list of leads.
    """
    st.markdown("### 📋 Inbound Lead Management & CRM Sync")

    if not leads:
        st.info("No leads match current filter criteria — leads will appear here once customers complete the chat and submit their interest.")
        return []

    # Free-text Search
    search_query = st.text_input("🔎 Quick Search (Name, Ref ID, Phone, Email)", "").strip().lower()

    filtered_leads = []
    for l in leads:
        searchable_text = f"{l.get('reference_id', '')} {l.get('name', '')} {l.get('phone', '')} {l.get('email', '')}".lower()
        if not search_query or search_query in searchable_text:
            filtered_leads.append(l)

    if not filtered_leads:
        st.warning(f"No leads match search query '{search_query}'.")
        return []

    score_icons = {
        "Hot": "🔥 Hot",
        "Warm": "🟡 Warm",
        "Cold": "❄️ Cold"
    }

    # Prepare DataFrame
    display_rows = []
    for l in filtered_leads:
        raw_score = l.get("lead_score") or "Warm"
        score_display = score_icons.get(raw_score, raw_score)

        display_rows.append({
            "Reference ID": l.get("reference_id"),
            "Score": score_display,
            "Name": l.get("name") or "Anonymous",
            "Phone": l.get("phone") or "-",
            "Email": l.get("email") or "-",
            "Category": l.get("loan_purpose"),
            "Requested (₹)": f"₹{float(l.get('requested_amount', 0)):,.0f}",
            "Monthly Income": f"₹{float(l.get('monthly_income', 0)):,.0f}",
            "DTI (%)": f"{float(l.get('dti_percent', 0)):.1f}%",
            "Product": l.get("recommended_product") or "-",
            "Eligibility": l.get("eligibility_status") or "-",
            "Status": l.get("status", "New"),
            "Date": str(l.get("created_at", ""))[:19].replace("T", " ")
        })

    df = pd.DataFrame(display_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # CSV Download Button for CRM Sync
    raw_df = pd.DataFrame(filtered_leads)
    csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download CSV (CRM Sync)",
        data=csv_bytes,
        file_name="loanlead_ai_crm_export.csv",
        mime="text/csv",
        help="Export current filtered view to CSV for synchronization with Salesforce, HubSpot, or LeadSquared."
    )

    return filtered_leads


def render_lead_detail(reference_id: str) -> None:
    """
    Renders detailed profile, financial eligibility, lead score, PII security logs,
    and conversation history for a specific lead, with instant PDF summary download.
    """
    all_leads = db_handler.get_all_leads()
    lead = next((l for l in all_leads if l.get("reference_id") == reference_id), None)

    if not lead:
        st.warning(f"Lead record '{reference_id}' not found.")
        return

    # Fetch conversation turns
    try:
        turns = db_handler.get_conversation_by_lead(reference_id)
    except Exception:
        turns = []

    score_badges = {
        "Hot": "🔥 Hot Lead (High Intent & Healthy Affordability)",
        "Warm": "🟡 Warm Lead (Standard Follow-up)",
        "Cold": "❄️ Cold Lead (Adjustment Required)"
    }
    lead_score_text = score_badges.get(lead.get("lead_score"), "🟡 Warm Lead")

    with st.expander(f"🔍 Lead Deep Dive & Audit: {lead.get('name', 'Anonymous')} ({reference_id})", expanded=True):
        # Action Bar: Status Update & PDF Download
        st.markdown("#### Lead Progression & Actions")
        col_st1, col_st2, col_st3 = st.columns([2, 1, 1])

        with col_st1:
            status_options = ["New", "Contacted", "Converted", "Rejected"]
            current_status = lead.get("status", "New")
            current_idx = status_options.index(current_status) if current_status in status_options else 0
            new_status = st.selectbox("Update Progression Status:", options=status_options, index=current_idx, key=f"status_select_{reference_id}")

        with col_st2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("💾 Save Status", key=f"save_status_{reference_id}", use_container_width=True):
                try:
                    db_handler.update_lead_status(reference_id, new_status)
                    st.success(f"Status updated to '{new_status}'!")
                    st.rerun()
                except Exception as update_err:
                    st.error(f"Failed to update status: {update_err}")

        with col_st3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            try:
                rec_mock = {
                    "recommended_product": lead.get("recommended_product"),
                    "recommended_rate": lead.get("recommended_rate"),
                    "estimated_emi": lead.get("estimated_emi"),
                    "dti_percent": lead.get("dti_percent"),
                    "eligibility_status": lead.get("eligibility_status"),
                    "lead_score": lead.get("lead_score")
                }
                pdf_bytes = generate_lead_summary_pdf(
                    profile_or_lead=lead,
                    recommendation_result=rec_mock,
                    conversation_history=turns
                )
                st.download_button(
                    label="📄 Download PDF",
                    data=pdf_bytes,
                    file_name=f"Lead_Summary_{reference_id}.pdf",
                    mime="application/pdf",
                    key=f"pdf_btn_{reference_id}",
                    use_container_width=True
                )
            except Exception as pdf_err:
                st.caption("PDF export ready upon lead confirmation.")

        st.markdown("---")

        # 3-Column Detailed Information
        c_prof, c_rec, c_audit = st.columns(3)

        with c_prof:
            st.markdown("##### 👤 Customer Profile")
            st.markdown(f"- **Name**: `{lead.get('name', 'Anonymous')}`")
            st.markdown(f"- **Phone**: `{lead.get('phone', 'N/A')}`")
            st.markdown(f"- **Email**: `{lead.get('email', 'N/A')}`")
            st.markdown(f"- **Employment**: `{lead.get('employment_type', 'N/A')}`")
            st.markdown(f"- **Monthly Income**: ₹{float(lead.get('monthly_income', 0)):,.0f}")
            st.markdown(f"- **Existing Obligations**: ₹{float(lead.get('existing_emi', 0)):,.0f}/mo")

        with c_rec:
            st.markdown("##### 🎯 Underwriting & Recommendation")
            st.markdown(f"- **Loan Category**: `{lead.get('loan_purpose', 'N/A')}`")
            st.markdown(f"- **Requested Principal**: ₹{float(lead.get('requested_amount', 0)):,.0f}")
            st.markdown(f"- **Requested Tenure**: `{lead.get('tenure_years', 0)} Years`")
            st.markdown(f"- **Recommended Product**: `{lead.get('recommended_product', 'N/A')}`")
            st.markdown(f"- **Interest Rate**: `{lead.get('recommended_rate', 0)}% p.a.`")
            st.markdown(f"- **Estimated EMI**: ₹{float(lead.get('estimated_emi', 0)):,.2f}/mo")
            st.markdown(f"- **Total DTI Ratio**: `{float(lead.get('dti_percent', 0)):.1f}%`")
            st.markdown(f"- **Status**: `{lead.get('eligibility_status', 'Qualified')}`")

        with c_audit:
            st.markdown("##### 🏷️ Lead Score & Metadata")
            st.markdown(f"- **Score**: **{lead_score_text}**")
            st.markdown(f"- **Lead Status**: `{lead.get('status', 'New')}`")
            st.markdown(f"- **Created At**: `{str(lead.get('created_at', ''))[:19].replace('T', ' ')}`")

            # Preferences Parsing
            prefs_raw = lead.get("preferences", "")
            try:
                if prefs_raw and prefs_raw.startswith("["):
                    prefs_list = json.loads(prefs_raw)
                    st.markdown(f"- **Customer Preferences**: `{', '.join(prefs_list)}`")
                elif prefs_raw:
                    st.markdown(f"- **Preferences**: `{prefs_raw}`")
            except Exception:
                pass

        # PII Security & Compliance Log
        st.markdown("---")
        st.markdown("##### 🛡️ PII Security & Compliance Log")
        pii_records = []
        for t in turns:
            if t.get("role") == "user":
                _, detected = pii_masker.mask_pii(t.get("message", ""))
                pii_records.extend(detected)

        if pii_records:
            st.markdown(
                f"<div style='background:#E8F5E9; border-left:4px solid #2E7D32; padding:0.6rem 1rem; border-radius:6px; margin-bottom:0.5rem; font-size:0.85rem; color:#1B5E20;'>"
                f"🔒 <strong>{len(pii_records)} Sensitive Data Snippets Redacted</strong>: Client-side PII sanitizer automatically scrubbed customer contact tokens prior to LLM processing."
                f"</div>",
                unsafe_allow_html=True
            )
            pii_table = []
            for rec in pii_records:
                pii_table.append({
                    "Entity Type": rec.get("type"),
                    "Redacted Token": rec.get("masked_token"),
                    "Action Taken": "Client-Side Regex Scrubbing",
                    "Audit Snippet": rec.get("original_snippet_redacted")
                })
            st.dataframe(pd.DataFrame(pii_table), use_container_width=True, hide_index=True)
        else:
            st.caption("No raw PII detected or transmitted in this conversation.")

        # Conversational Transcript
        st.markdown("---")
        st.markdown("##### 💬 Grounded Conversation History")

        if turns:
            transcript_container = st.container()
            with transcript_container:
                for t in turns:
                    role = t.get("role", "user")
                    stage = t.get("stage", "")
                    content = t.get("message", "")
                    ts = str(t.get("timestamp", ""))[:19].replace("T", " ")

                    avatar = "🧑‍💼" if role == "assistant" else "👤"
                    with st.chat_message(role, avatar=avatar):
                        st.markdown(f"**{role.capitalize()}** `{stage}` <span style='font-size: 0.75rem; color: #94A3B8;'>[{ts}]</span>", unsafe_allow_html=True)
                        st.markdown(content)
        else:
            st.caption("No conversational turns recorded for this lead.")


def render_policy_management_view() -> None:
    """
    Renders the Dynamic Bank Policy CRUD Management Portal (Phase 1, 2 & 3).
    Allows administrators to View, Add, Edit, and Delete operational bank policies,
    with automatic RAG vector store re-indexing and strict validation bounds.
    """
    st.markdown("### ⚙️ Dynamic Bank Policy Engine & Compliance Manager")
    st.caption("Central policy orchestration portal: Create, update, and manage official lending guidelines with automatic RAG vector store re-indexing.")

    # 4-Tab Action Interface
    tab_view, tab_add, tab_edit, tab_delete = st.tabs([
        "📋 View Policies",
        "➕ Add New Policy",
        "✏️ Edit Policy",
        "🗑️ Remove Policy"
    ])

    # Category choices for standard bank lending across 8 categories
    standard_categories = [
        "Personal Loan",
        "Home Loan",
        "Education Loan",
        "Vehicle Loan",
        "Business Loan",
        "Gold Loan",
        "Loan Against Property",
        "Special / Micro-Loan",
        "Risk & Eligibility",
        "Fee Schedule",
        "Compliance & Governance"
    ]

    # --- TAB 1: VIEW POLICIES ---
    with tab_view:
        c_sync_btn, _ = st.columns([2, 2])
        with c_sync_btn:
            if st.button("🔄 Sync / Re-Seed All from Authoritative Manual (loan_policies.md)", use_container_width=True, help="Force reload and re-index all 11 enterprise policy sections into SQLite and ChromaDB."):
                reseeded_count = db_handler.seed_policies_from_markdown(force_reseed=True)
                st.success(f"Successfully resynced {reseeded_count} policies from loan_policies.md into SQLite & ChromaDB!")
                st.rerun()

        try:
            policies = db_handler.get_all_bank_policies()
        except Exception as e:
            st.error(f"Error loading policies: {e}")
            policies = []

        if not policies:
            st.info("No bank policies found in database. Click 'Sync / Re-Seed All' above or use 'Add New Policy'.")
        else:
            # Top Summary Metrics
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            with p_col1:
                st.metric("Total Active Policies", f"{len(policies)}")
            with p_col2:
                cat_count = len(set(p.get("category") for p in policies))
                st.metric("Policy Categories", f"{cat_count}")
            with p_col3:
                avg_min_rate = sum(float(p.get("min_interest_rate", 0)) for p in policies) / len(policies)
                st.metric("Avg Rate Floor", f"{avg_min_rate:.2f}% p.a.")
            with p_col4:
                avg_dti = sum(float(p.get("max_dti_pct", 0)) for p in policies) / len(policies)
                st.metric("Avg Max DTI Cap", f"{avg_dti:.1f}%")

            st.markdown("---")

            # Category Filter
            all_policy_cats = sorted(list(set(p.get("category") for p in policies)))
            selected_cat = st.selectbox("Filter by Category:", ["All Categories"] + all_policy_cats, index=0)

            filtered_policies = policies if selected_cat == "All Categories" else [p for p in policies if p.get("category") == selected_cat]

            for pol in filtered_policies:
                p_id = pol.get("policy_id")
                p_name = pol.get("policy_name")
                p_cat = pol.get("category")
                min_rate = pol.get("min_interest_rate", 0.0)
                max_dti = pol.get("max_dti_pct", 0.0)
                mora_terms = pol.get("moratorium_terms", "None")
                coapp = bool(pol.get("coapplicant_required"))
                tax80e = bool(pol.get("tax_deductible_80e"))
                collat = bool(pol.get("collateral_required"))
                last_up = pol.get("last_updated", "N/A")
                rules = pol.get("rules_markdown", "")

                with st.expander(f"📌 [{p_cat}] {p_name} (ID: #{p_id})", expanded=False):
                    c_m1, c_m2, c_m3 = st.columns(3)
                    with c_m1:
                        st.markdown(f"**Rate Floor**: `{min_rate}% p.a.`")
                    with c_m2:
                        st.markdown(f"**Max DTI Cap**: `{max_dti}%`")
                    with c_m3:
                        st.markdown(f"**Last Updated**: `{last_up}`")

                    # Taxonomy & Underwriting Badges
                    badge_coapp = "<span style='background:#E0F2FE; color:#0369A1; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600;'>👥 Mandatory Co-Applicant</span>" if coapp else "<span style='background:#F1F5F9; color:#475569; padding:2px 8px; border-radius:4px; font-size:0.8rem;'>👤 Single Applicant</span>"
                    badge_tax = "<span style='background:#DCFCE7; color:#15803D; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600;'>📜 Section 80E Tax Deductible</span>" if tax80e else "<span style='background:#F1F5F9; color:#475569; padding:2px 8px; border-radius:4px; font-size:0.8rem;'>❌ Non-80E</span>"
                    badge_sec = "<span style='background:#FEF3C7; color:#B45309; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600;'>🔒 Collateral Required</span>" if collat else "<span style='background:#ECFDF5; color:#047857; padding:2px 8px; border-radius:4px; font-size:0.8rem;'>🔓 100% Unsecured</span>"

                    st.markdown(
                        f"""
                        <div style="margin: 0.5rem 0; display:flex; gap: 0.5rem; flex-wrap: wrap;">
                            {badge_coapp} {badge_tax} {badge_sec}
                        </div>
                        <div style="font-size:0.85rem; color:#1E3A8A; background:#EFF6FF; padding:0.4rem 0.8rem; border-radius:6px; margin-bottom:0.6rem;">
                            ⏳ <strong>Moratorium Framework</strong>: {mora_terms}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown("##### Guidelines & Lending Rules")
                    st.markdown(rules)

    # --- TAB 2: ADD NEW POLICY ---
    with tab_add:
        st.markdown("#### ➕ Create New Bank Policy")
        st.caption("Configure official policy terms. Publishing will automatically re-index the RAG vector store for instant AI advisor compliance.")

        with st.form("add_policy_form"):
            c_cat, c_name = st.columns([1, 2])
            with c_cat:
                new_cat = st.selectbox("Policy Category", options=standard_categories, index=0)
            with c_name:
                new_name = st.text_input("Policy Title", placeholder="e.g. Overseas Tier-1 University Education Sponsorship")

            c_rate, c_dti = st.columns(2)
            with c_rate:
                new_rate = st.number_input(
                    "Interest Rate Floor (% p.a.)",
                    min_value=5.0,
                    max_value=35.0,
                    value=8.45 if new_cat == "Education Loan" else 10.5,
                    step=0.05,
                    help="Strict validation floor: Prevents unauthorized lower interest promises."
                )
            with c_dti:
                new_dti = st.number_input(
                    "Maximum DTI Ceiling (%)",
                    min_value=20.0,
                    max_value=80.0,
                    value=60.0 if new_cat in ["Education Loan", "Home Loan"] else 55.0,
                    step=1.0,
                    help="Regulatory Debt-to-Income ceiling for this policy."
                )

            new_moratorium = st.text_input(
                "Moratorium Terms & Grace Period",
                value="Course Duration + 12 Months Grace Period" if new_cat == "Education Loan" else "None",
                placeholder="e.g. Course Duration + 12 Months Grace Period or 18 Months Construction"
            )

            st.markdown("##### Commercial Banking & Statutory Flags")
            c_chk1, c_chk2, c_chk3 = st.columns(3)
            with c_chk1:
                new_coapp = st.checkbox("Mandatory Co-Applicant", value=(new_cat == "Education Loan"))
            with c_chk2:
                new_tax80e = st.checkbox("Section 80E Tax Deduction", value=(new_cat == "Education Loan"))
            with c_chk3:
                new_collat = st.checkbox("Collateral Required", value=(new_cat in ["Home Loan", "Gold Loan", "Loan Against Property"]))

            new_rules = st.text_area(
                "Markdown Rules & Lending Guidelines",
                height=220,
                placeholder=(
                    "- **Base Interest Rate Floor**: 8.45% p.a.\n"
                    "- **Study Moratorium**: Course Duration + 12 Months.\n"
                    "- **Co-Applicant**: Mandatory parent/guardian co-obligation.\n"
                    "- **Tax Benefits**: 100% interest deduction under Section 80E.\n"
                    "- **Regulatory DTI Cap**: 60%."
                )
            )

            submit_new_policy = st.form_submit_button("🚀 Publish Policy & Re-Index Vector Store", type="primary", use_container_width=True)

            if submit_new_policy:
                if not new_name.strip():
                    st.error("Please enter a valid Policy Title.")
                elif not new_rules.strip():
                    st.error("Please provide Markdown Rules & Guidelines.")
                else:
                    try:
                        with st.spinner("Persisting policy and synchronizing RAG vector embeddings..."):
                            pol_id = db_handler.add_bank_policy(
                                category=new_cat,
                                name=new_name,
                                rules=new_rules,
                                min_rate=new_rate,
                                max_dti=new_dti,
                                moratorium_terms=new_moratorium,
                                coapplicant_required=new_coapp,
                                tax_deductible_80e=new_tax80e,
                                collateral_required=new_collat,
                                sync_rag=True
                            )
                        st.success(f"🎉 Policy '#{pol_id} - {new_name}' published and RAG vector store successfully synchronized!")
                        st.rerun()
                    except Exception as add_err:
                        st.error(f"Error publishing policy: {add_err}")

    # --- TAB 3: EDIT POLICY ---
    with tab_edit:
        st.markdown("#### ✏️ Update Existing Bank Policy")
        st.caption("Select a policy to edit. Saving updates triggers instant RAG vector store desynchronization and re-indexing.")

        all_pols = db_handler.get_all_bank_policies()
        if not all_pols:
            st.info("No policies available to edit.")
        else:
            pol_options = {f"#{p['policy_id']} | {p['policy_name']} ({p['category']})": p['policy_id'] for p in all_pols}
            selected_pol_label = st.selectbox("Select Policy to Edit:", list(pol_options.keys()))
            selected_id = pol_options[selected_pol_label]
            target_pol = db_handler.get_policy_by_id(selected_id)

            if target_pol:
                with st.form("edit_policy_form"):
                    e_col1, e_col2 = st.columns([1, 2])
                    with e_col1:
                        current_cat = target_pol.get("category", "Personal Loan")
                        cat_idx = standard_categories.index(current_cat) if current_cat in standard_categories else 0
                        edit_cat = st.selectbox("Policy Category", options=standard_categories, index=cat_idx)
                    with e_col2:
                        edit_name = st.text_input("Policy Title", value=target_pol.get("policy_name", ""))

                    e_r_col1, e_r_col2 = st.columns(2)
                    with e_r_col1:
                        edit_rate = st.number_input(
                            "Interest Rate Floor (% p.a.)",
                            min_value=5.0,
                            max_value=35.0,
                            value=float(target_pol.get("min_interest_rate") or 10.0),
                            step=0.05
                        )
                    with e_r_col2:
                        edit_dti = st.number_input(
                            "Maximum DTI Ceiling (%)",
                            min_value=20.0,
                            max_value=80.0,
                            value=float(target_pol.get("max_dti_pct") or 55.0),
                            step=1.0
                        )

                    edit_moratorium = st.text_input(
                        "Moratorium Terms & Grace Period",
                        value=target_pol.get("moratorium_terms", "None")
                    )

                    st.markdown("##### Commercial Banking & Statutory Flags")
                    e_chk1, e_chk2, e_chk3 = st.columns(3)
                    with e_chk1:
                        edit_coapp = st.checkbox("Mandatory Co-Applicant", value=bool(target_pol.get("coapplicant_required")))
                    with e_chk2:
                        edit_tax80e = st.checkbox("Section 80E Tax Deduction", value=bool(target_pol.get("tax_deductible_80e")))
                    with e_chk3:
                        edit_collat = st.checkbox("Collateral Required", value=bool(target_pol.get("collateral_required")))

                    edit_rules = st.text_area(
                        "Markdown Rules & Lending Guidelines",
                        value=target_pol.get("rules_markdown", ""),
                        height=220
                    )

                    save_edit_btn = st.form_submit_button("💾 Save Policy Updates & Re-Index", type="primary", use_container_width=True)

                    if save_edit_btn:
                        if not edit_name.strip() or not edit_rules.strip():
                            st.error("Title and Markdown Rules cannot be empty.")
                        else:
                            try:
                                with st.spinner("Updating policy and synchronizing vector store..."):
                                    db_handler.update_bank_policy(
                                        policy_id=selected_id,
                                        category=edit_cat,
                                        name=edit_name,
                                        rules=edit_rules,
                                        min_rate=edit_rate,
                                        max_dti=edit_dti,
                                        moratorium_terms=edit_moratorium,
                                        coapplicant_required=edit_coapp,
                                        tax_deductible_80e=edit_tax80e,
                                        collateral_required=edit_collat,
                                        sync_rag=True
                                    )
                                st.success(f"✅ Policy #{selected_id} updated and RAG vector store re-indexed!")
                                st.rerun()
                            except Exception as edit_err:
                                st.error(f"Error updating policy: {edit_err}")

    # --- TAB 4: DELETE POLICY ---
    with tab_delete:
        st.markdown("#### 🗑️ Remove Bank Policy")
        st.caption("Deleting a policy removes it from SQLite and refreshes vector embeddings so the AI advisor no longer references it.")

        all_pols_del = db_handler.get_all_bank_policies()
        if not all_pols_del:
            st.info("No policies available to remove.")
        else:
            del_options = {f"#{p['policy_id']} | {p['policy_name']} ({p['category']})": p['policy_id'] for p in all_pols_del}
            del_label = st.selectbox("Select Policy to Remove:", list(del_options.keys()), key="del_policy_select")
            del_id = del_options[del_label]
            del_target = db_handler.get_policy_by_id(del_id)

            if del_target:
                st.warning(f"⚠️ You are about to permanently delete **#{del_id} - {del_target.get('policy_name')}** ({del_target.get('category')}).")
                confirm_del = st.checkbox("I confirm that I want to remove this bank policy permanently.", value=False)

                if st.button("🗑️ Delete Policy Permanently", type="primary", disabled=not confirm_del):
                    try:
                        with st.spinner("Removing policy and re-indexing vector store..."):
                            db_handler.delete_bank_policy(del_id, sync_rag=True)
                        st.success(f"Policy #{del_id} removed and vector store refreshed.")
                        st.rerun()
                    except Exception as del_err:
                        st.error(f"Failed to delete policy: {del_err}")


def render_catalog_view() -> None:
    """
    Renders the expanded 80 loan products catalog with category, sub-type,
    target audience, interest rate, rate type, security status, and internal bank margin analytics.
    """
    st.markdown("### 🏷️ Expanded Loan Product Catalog (80 Products)")
    st.caption("Central product master covering 8 major categories with audience segmentation and bank profitability margins:")

    try:
        products = db_handler.get_all_loan_products()
    except Exception as e:
        st.error(f"Error fetching catalog: {e}")
        products = []

    if not products:
        st.warning("Catalog is empty. Click 'Reseed Catalog' in the sidebar to populate 80 loan products.")
        return

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Catalog Products", f"{len(products)}")
    with m2:
        categories_count = len(set(p.get("category") for p in products))
        st.metric("Loan Categories", f"{categories_count}")
    with m3:
        avg_rate = sum(float(p.get("interest_rate", 0)) for p in products) / len(products)
        st.metric("Avg Interest Rate", f"{avg_rate:.2f}% p.a.")
    with m4:
        avg_margin = sum(float(p.get("bank_margin_percent", 0)) for p in products) / len(products)
        st.metric("Avg Bank Margin", f"{avg_margin:.2f}%")

    # Filter controls for catalog table
    cat_col1, cat_col2 = st.columns(2)
    with cat_col1:
        cat_filter = st.multiselect(
            "Filter by Category:",
            options=sorted(list(set(p.get("category") for p in products))),
            default=[]
        )
    with cat_col2:
        aud_filter = st.multiselect(
            "Filter by Target Audience:",
            options=sorted(list(set(p.get("target_audience") for p in products))),
            default=[]
        )

    filtered_prods = products
    if cat_filter:
        filtered_prods = [p for p in filtered_prods if p.get("category") in cat_filter]
    if aud_filter:
        filtered_prods = [p for p in filtered_prods if p.get("target_audience") in aud_filter]

    prod_rows = []
    for p in filtered_prods:
        mora_txt = "Yes" if p.get("moratorium_allowed") else "No"
        sec_txt = "Secured" if p.get("collateral_required") else "Unsecured"
        min_amt = float(p.get("min_amount", 0.0))
        max_amt = float(p.get("max_amount", 0.0))
        amt_str = f"₹{min_amt/100000:.1f}L - ₹{max_amt/100000:.1f}L" if max_amt >= 100000 else f"₹{min_amt:,.0f} - ₹{max_amt:,.0f}"

        prod_rows.append({
            "Product ID": p.get("product_id"),
            "Product Name": p.get("product_name"),
            "Category": p.get("category"),
            "Variant / Sub-Type": p.get("sub_type_name") or p.get("sub_type"),
            "Target Audience": p.get("target_audience"),
            "Rate (%)": f"{p.get('interest_rate')}% ({p.get('rate_type', 'Fixed')})",
            "Tenure": f"{p.get('max_tenure_years')} Yrs ({p.get('max_tenure_months', p.get('max_tenure_years', 0)*12)} Mo)",
            "Min Income": f"₹{float(p.get('min_income', 0)):,.0f}",
            "Loan Limits": amt_str,
            "Min CIBIL": p.get("min_credit_score", 650),
            "DTI Cap": f"{p.get('max_dti_limit', 55):.0f}%",
            "Moratorium": mora_txt,
            "Security": sec_txt,
            "Bank Margin": f"{p.get('bank_margin_percent')}%",
            "Flexibility": f"{p.get('flexibility_score', 5)}/10"
        })

    st.dataframe(pd.DataFrame(prod_rows), use_container_width=True, hide_index=True)


def render_compliance_audit_view() -> None:
    """
    Renders global PII scrubbing logs, compliance rules, and data governance reports.
    """
    st.markdown("### 🛡️ Enterprise Data Privacy & Compliance Center")
    st.caption("Real-time monitoring of client-side PII scrubbing, DTI ceilings, and banking regulatory guardrails:")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div style="background:#F0FDF4; border:1px solid #BBF7D0; border-radius:10px; padding:1rem;">
                <div style="font-weight:700; color:#166534;">🔒 Zero-PII Cloud Transmission</div>
                <div style="font-size:0.85rem; color:#374151; margin-top:0.4rem;">
                    Phone numbers, email addresses, and PAN IDs are masked on the client side prior to sending any payload to LLMs.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            """
            <div style="background:#EFF6FF; border:1px solid #BFDBFE; border-radius:10px; padding:1rem;">
                <div style="font-weight:700; color:#1E40AF;">⚖️ Hard DTI Ceilings</div>
                <div style="font-size:0.85rem; color:#374151; margin-top:0.4rem;">
                    Strict affordability caps (Max 55% Salaried, Max 50% Self-Employed, Max 60% Home/Education) enforced in Python with zero arithmetic hallucination.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            """
            <div style="background:#FEF3C7; border:1px solid #FDE68A; border-radius:10px; padding:1rem;">
                <div style="font-weight:700; color:#92400E;">📜 Grounded RAG Guidance</div>
                <div style="font-size:0.85rem; color:#374151; margin-top:0.4rem;">
                    All interest rates, LTV limits, moratorium periods, and foreclosure fee advice are grounded in official bank policy documentation via ChromaDB.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("#### 🔍 Recent PII Redaction Audit Logs Across All Sessions")

    all_leads = db_handler.get_all_leads()
    all_pii_records = []
    for lead in all_leads:
        ref_id = lead.get("reference_id")
        try:
            turns = db_handler.get_conversation_by_lead(ref_id)
            for t in turns:
                if t.get("role") == "user":
                    _, detected = pii_masker.mask_pii(t.get("message", ""))
                    for d in detected:
                        d["lead_ref"] = ref_id
                        d["timestamp"] = str(t.get("timestamp", ""))[:19].replace("T", " ")
                        all_pii_records.append(d)
        except Exception:
            pass

    if all_pii_records:
        df_pii = pd.DataFrame([{
            "Lead Ref": r.get("lead_ref"),
            "Entity Type": r.get("type"),
            "Scrubbed Token": r.get("masked_token"),
            "Action": "Client-Side Regex Scrubbing",
            "Redacted Snippet": r.get("original_snippet_redacted"),
            "Timestamp": r.get("timestamp")
        } for r in all_pii_records])
        st.dataframe(df_pii, use_container_width=True, hide_index=True)
    else:
        st.info("No sensitive PII tokens detected in recent sessions. Clean compliance state.")


def render_admin_dashboard(user: Optional[Dict[str, Any]] = None) -> None:
    """
    Main entrypoint for the Executive & Marketing Dashboard view.
    Strictly isolated and only rendered after admin credential verification.
    Always renders the Admin Sidebar for view navigation and controls.
    """
    # 1. Always Render the Dedicated Admin Sidebar
    sidebar_state = render_admin_sidebar(user=user)
    selected_view = sidebar_state.get("selected_view", "📊 Executive Overview & KPIs")
    filters = sidebar_state.get("filters", {})

    user_name = (user.get("full_name") or user.get("username") or "Administrator") if user else "Administrator"

    render_header(
        title="Executive Marketing & Lending Operations",
        subtitle="Real-Time Lead Telemetry, Affordability Analytics, and Interaction Auditing"
    )

    # Top Bar: Admin User Pill & Sign Out
    col_dash_title, col_logout = st.columns([5, 1])
    with col_dash_title:
        st.markdown(
            f"""
            <div class="user-profile-pill">
                🛡️ <span>Logged in as: <strong>{user_name}</strong> (Executive Administrator)</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_logout:
        if st.button("🔒 Sign Out", key="admin_top_signout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.user_role = None
            st.rerun()

    # View Routing based on Sidebar Navigation
    if "📊 Executive Overview" in selected_view:
        # KPI Summary Cards
        render_kpi_cards()
        st.markdown("---")

        # Fetch Filtered Leads from DB
        try:
            leads = db_handler.get_all_leads(filters=filters)
        except Exception as e:
            st.error(f"Error querying leads from SQLite database: {e}")
            leads = []

        # Render Lead Table & CSV Export
        visible_leads = render_lead_table(leads)

        # Deep Dive Detail View
        if visible_leads:
            st.markdown("---")
            st.markdown("### 🔍 Inspect Lead Record")

            options = [
                f"{l['reference_id']} | {l.get('name', 'Anonymous')} ({l.get('loan_purpose', '')} - ₹{float(l.get('requested_amount', 0)):,.0f})"
                for l in visible_leads
            ]

            selected_option = st.selectbox(
                "Select Lead for Deep-Dive Audit & Status Updates:",
                options=options,
                index=0
            )

            selected_ref_id = selected_option.split(" | ")[0]
            render_lead_detail(selected_ref_id)

    elif "📋 Inbound Leads" in selected_view:
        try:
            leads = db_handler.get_all_leads(filters=filters)
        except Exception as e:
            st.error(f"Error querying leads from SQLite database: {e}")
            leads = []

        visible_leads = render_lead_table(leads)

        if visible_leads:
            st.markdown("---")
            st.markdown("### 🔍 Inspect Lead Record")

            options = [
                f"{l['reference_id']} | {l.get('name', 'Anonymous')} ({l.get('loan_purpose', '')} - ₹{float(l.get('requested_amount', 0)):,.0f})"
                for l in visible_leads
            ]

            selected_option = st.selectbox(
                "Select Lead for Deep-Dive Audit & Status Updates:",
                options=options,
                index=0
            )

            selected_ref_id = selected_option.split(" | ")[0]
            render_lead_detail(selected_ref_id)

    elif "⚙️ Dynamic Policy Engine" in selected_view:
        render_policy_management_view()

    elif "🏷️ Loan Products Catalog" in selected_view:
        render_catalog_view()

    elif "🛡️ PII & Compliance" in selected_view:
        render_compliance_audit_view()
