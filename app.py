"""
LoanLead AI - Main Streamlit Application.
Strictly separated Customer Portal and Executive Admin Portal with isolated authentication.
"""

import json
import logging
from pathlib import Path
import streamlit as st

from src import auth
import src.config as config
from src.ai_engine import conversation_agent, profile_extractor, rag_retriever, recommendation
from src.ai_engine.llm_client import LLMClientError
from src.database import db_handler
from src.ui.admin_views import render_admin_dashboard
from src.ui.components import (
    render_chat_panel,
    render_header,
    render_profile_sidebar,
    render_recommendation_cards,
    render_sources_expander,
)
from src.ui.styles import inject_custom_css
from src.utils import pdf_generator

logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="LoanLead AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply customized high-trust banking visual aesthetic
inject_custom_css()


# Initialize database tables, vector index, and default credentials once per session
@st.cache_resource(show_spinner=False)
def init_application_services() -> bool:
    """Initialize database tables, vector index, catalog, and default users."""
    db_handler.init_db()
    db_handler.seed_catalog_from_json()
    auth.seed_default_users()
    rag_retriever.build_index(force_rebuild=False)

    # Demo Safety: Pre-seed initial sample lead if database is empty
    try:
        existing_leads = db_handler.get_all_leads()
        if not existing_leads:
            seed_profile = {
                "name": "Rohan Mehta",
                "phone": "+91 98765 43210",
                "email": "rohan.mehta@example.com",
                "employment_type": "Salaried",
                "monthly_income": 75000.0,
                "existing_emi": 8000.0,
                "loan_purpose": "Home",
                "requested_amount": 2000000.0,
                "tenure_years": 20,
                "preferences": ["low EMI"],
                "status": "New",
                "user_id": "USR-0BD30AB5"
            }
            rec_res = recommendation.get_recommendation(seed_profile)
            top_prod = rec_res["recommendations"][0] if rec_res.get("recommendations") else {}
            score = recommendation.calculate_lead_score(seed_profile, rec_res)
            top_prod["lead_score"] = score
            seed_profile["lead_score"] = score

            seed_ref_id = db_handler.create_lead(seed_profile, top_prod, user_id=seed_profile["user_id"])
            db_handler.save_conversation_turn(seed_ref_id, "assistant", conversation_agent.get_greeting(), "Discover", user_id=seed_profile["user_id"])
            db_handler.save_conversation_turn(
                seed_ref_id,
                "user",
                "Hi, I am looking for a 20 lakh home loan for 20 years. I earn Rs. 75,000 monthly.",
                "Qualify",
                user_id=seed_profile["user_id"]
            )
            db_handler.save_conversation_turn(
                seed_ref_id,
                "assistant",
                "Great! The Home Advantage loan fits your requirements with a 8.5% interest rate.",
                "Recommend",
                user_id=seed_profile["user_id"]
            )
    except Exception as seed_err:
        logger.warning("Startup pre-seeding notice: %s", seed_err)

    return True


init_application_services()


# Session State Initialization
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user" not in st.session_state:
    st.session_state.user = None

if "user_role" not in st.session_state:
    st.session_state.user_role = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": conversation_agent.get_greeting()}
    ]

if "profile" not in st.session_state:
    st.session_state.profile = {}

if "recommendation_result" not in st.session_state:
    st.session_state.recommendation_result = None

if "lead_reference_id" not in st.session_state:
    st.session_state.lead_reference_id = None

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False

if "analysis_request" not in st.session_state:
    # Volatile turn-scoped analytical parameters (e.g. comparison ranges,
    # target EMI inputs).  Cleared at the start of every new user turn so
    # temporary values never pollute the persistent customer_profile.
    st.session_state.analysis_request = {}


def login_customer_persona(persona_name: str) -> None:
    """Logs in as a specific demo customer persona with pre-configured profile details."""
    users_file = Path("data/raw/synthetic_users.json")
    matched = None
    if users_file.exists():
        try:
            with open(users_file, "r", encoding="utf-8") as f:
                personas = json.load(f)
            matched = next((p for p in personas if p.get("persona_name") == persona_name), None)
        except Exception:
            matched = None

    name = matched.get("name") if matched else "Valued Customer"
    username = name.split()[0].lower() if name else "customer"

    # Authenticate or retrieve user
    user_rec = auth.authenticate_user(username, "password123")
    if not user_rec:
        user_rec = auth.create_guest_session()
        user_rec["full_name"] = name

    st.session_state.authenticated = True
    st.session_state.user = user_rec
    st.session_state.user_role = "customer"

    # Populate persona profile
    user_phone = user_rec.get("phone") or (matched.get("phone") if matched else "9876543210")
    user_email = user_rec.get("email") or (matched.get("email") if matched else f"{username}@example.com")

    if matched:
        st.session_state.profile = {
            "name": matched.get("name"),
            "email": user_email,
            "phone": user_phone,
            "employment_type": matched.get("employment_type"),
            "monthly_income": float(matched.get("monthly_income")),
            "existing_emi": float(matched.get("existing_emi")),
            "loan_purpose": matched.get("loan_purpose"),
            "requested_amount": float(matched.get("requested_amount")),
            "tenure_years": int(matched.get("tenure_years")),
            "preferences": matched.get("preferences", []),
            "user_id": user_rec.get("user_id"),
            "recommendation_generated": False
        }
        st.session_state.chat_history = [
            {"role": "assistant", "content": conversation_agent.get_greeting()},
            {
                "role": "user",
                "content": (
                    f"Hi, I'm {matched.get('name')}. I am {matched.get('employment_type').lower()} with a monthly income "
                    f"of ₹{matched.get('monthly_income'):,.0f} and current EMI of ₹{matched.get('existing_emi'):,.0f}. "
                    f"I would like to apply for a ₹{matched.get('requested_amount'):,.0f} {matched.get('loan_purpose')} loan for {matched.get('tenure_years')} years."
                )
            }
        ]
    else:
        st.session_state.profile = {
            "user_id": user_rec.get("user_id"),
            "name": user_rec.get("full_name"),
            "email": user_email,
            "phone": user_phone
        }
        st.session_state.chat_history = [
            {"role": "assistant", "content": conversation_agent.get_greeting()}
        ]

    st.session_state.recommendation_result = None
    st.session_state.lead_reference_id = None
    st.session_state.last_sources = []
    st.session_state.form_submitted = False
    st.rerun()


def is_policy_question(text: str) -> bool:
    """Heuristic detector for policy, document, rule, or FAQ inquiries.

    Intentionally restricted to keyword matching only — the presence of '?'
    alone is NOT sufficient, as general conversational questions would
    otherwise trigger a costly RAG retrieval on every turn.
    """
    lowered = text.lower()
    policy_keywords = [
        "prepay", "prepayment", "foreclose", "document", "documents", "tenure",
        "process", "processing", "eligibility", "penalty", "interest", "rate",
        "dti", "faq", "policy", "rule", "rules", "how long", "turnaround", "kyc"
    ]
    return any(kw in lowered for kw in policy_keywords)


# ==============================================================================
# 1. GATEWAY: AUTHENTICATION & PORTAL SEPARATION
# ==============================================================================
if not st.session_state.authenticated:
    render_header(
        title="CredAI Retail Banking Portal",
        subtitle="Secure AI-Powered Financial Advisory & Executive Lending Operations"
    )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    auth_col1, auth_col2, auth_col3 = st.columns([1, 4, 1])

    with auth_col2:
        auth_tab_cust, auth_tab_admin = st.tabs(["👤 Retail Customer Portal", "🛡️ Bank Staff / Admin Access"])

        # --- Tab 1: Customer Access ---
        with auth_tab_cust:
            st.markdown("### 🏦 Welcome to Retail Loan Advisory")
            st.caption("Log in, create an account, or select a demo evaluation persona:")

            cust_flow_login, cust_flow_signup, cust_flow_demo = st.tabs([
                "🔐 Customer Login",
                "📝 Create Account (Sign Up)",
                "⚡ 1-Click Demo Personas"
            ])

            # Sub-Tab 1: Customer Login
            with cust_flow_login:
                with st.form("cust_login_form"):
                    st.markdown("##### Sign in to your Customer Account")
                    cust_login_id = st.text_input("Email Address or Username", placeholder="e.g. rohan.mehta@example.com or rohan", key="c_log_id")
                    cust_login_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="c_log_pwd")
                    cust_login_btn = st.form_submit_button("🚀 Sign In to Customer Portal", type="primary", use_container_width=True)

                    if cust_login_btn:
                        user = auth.authenticate_customer(cust_login_id, cust_login_pass)
                        if user:
                            st.session_state.authenticated = True
                            st.session_state.user = user
                            st.session_state.user_role = "customer"
                            st.session_state.profile = {
                                "user_id": user["user_id"],
                                "name": user["full_name"],
                                "email": user["email"],
                                "phone": user.get("phone", "")
                            }
                            st.session_state.chat_history = [{"role": "assistant", "content": conversation_agent.get_greeting()}]
                            st.session_state.recommendation_result = None
                            st.session_state.lead_reference_id = None
                            st.session_state.last_sources = []
                            st.session_state.form_submitted = False
                            st.success(f"Welcome back, {user['full_name']}!")
                            st.rerun()
                        else:
                            st.error("Invalid email or password.")

            # Sub-Tab 2: Customer Sign Up
            with cust_flow_signup:
                with st.form("cust_signup_form"):
                    st.markdown("##### Create a New Customer Profile")
                    su_name = st.text_input("Full Name *", placeholder="e.g. Suraj Sharma", key="su_name")
                    su_email = st.text_input("Email Address *", placeholder="e.g. suraj@example.com", key="su_email")
                    su_phone = st.text_input("Mobile Phone Number *", placeholder="e.g. 9876543210", key="su_phone")
                    
                    su_col1, su_col2 = st.columns(2)
                    with su_col1:
                        su_pass = st.text_input("Password (min 6 characters) *", type="password", key="su_pass")
                    with su_col2:
                        su_confirm = st.text_input("Confirm Password *", type="password", key="su_confirm")

                    su_submit_btn = st.form_submit_button("✨ Register & Start Advisory", type="primary", use_container_width=True)

                    if su_submit_btn:
                        try:
                            created_user = auth.register_customer(
                                full_name=su_name,
                                email=su_email,
                                phone=su_phone,
                                password=su_pass,
                                confirm_password=su_confirm
                            )
                            st.session_state.authenticated = True
                            st.session_state.user = created_user
                            st.session_state.user_role = "customer"
                            st.session_state.profile = {
                                "user_id": created_user["user_id"],
                                "name": created_user["full_name"],
                                "email": created_user["email"],
                                "phone": created_user["phone"]
                            }
                            st.session_state.chat_history = [{"role": "assistant", "content": conversation_agent.get_greeting()}]
                            st.session_state.recommendation_result = None
                            st.session_state.lead_reference_id = None
                            st.session_state.last_sources = []
                            st.session_state.form_submitted = False
                            st.success("Account created successfully! Welcome to CredAI Bank.")
                            st.rerun()
                        except ValueError as val_err:
                            st.error(str(val_err))
                        except Exception as sys_err:
                            logger.error("Signup exception: %s", sys_err)
                            st.error("Could not complete registration. Please verify your details.")

            # Sub-Tab 3: Demo Personas
            with cust_flow_demo:
                st.markdown("##### Instant Evaluation Access")
                c_d1, c_d2 = st.columns(2)
                with c_d1:
                    if st.button("🏠 Rohan Mehta\n(Salaried Home Loan)", use_container_width=True):
                        login_customer_persona("Salaried Home Buyer")
                    if st.button("💼 Vikram Nair\n(Over-Leveraged DTI)", use_container_width=True):
                        login_customer_persona("Self-Employed Over-Leveraged")

                with c_d2:
                    if st.button("⚡ Ananya Rao\n(EV Vehicle Loan)", use_container_width=True):
                        login_customer_persona("EV First-Time Buyer")
                    if st.button("✨ Continue as Guest\n(New Customer)", use_container_width=True):
                        guest = auth.create_guest_session()
                        st.session_state.authenticated = True
                        st.session_state.user = guest
                        st.session_state.user_role = "customer"
                        st.session_state.profile = {
                            "user_id": guest["user_id"],
                            "name": guest["full_name"],
                            "email": "",
                            "phone": ""
                        }
                        st.session_state.chat_history = [{"role": "assistant", "content": conversation_agent.get_greeting()}]
                        st.session_state.recommendation_result = None
                        st.session_state.lead_reference_id = None
                        st.session_state.last_sources = []
                        st.session_state.form_submitted = False
                        st.rerun()

        # --- Tab 2: Admin Access ---
        with auth_tab_admin:
            st.markdown("### 🔒 Executive & Lending Operations")
            st.caption("Authorized access for Bank Loan Officers, Relationship Managers, and Marketing Executives.")

            with st.form("admin_gateway_form"):
                admin_user = st.text_input("Admin Username", value="admin")
                admin_pass = st.text_input("Admin Passcode", type="password", placeholder="Enter admin passcode (default: admin123)")
                admin_submit = st.form_submit_button("Authenticate & Access Dashboard", type="primary", use_container_width=True)

                if admin_submit:
                    user = auth.authenticate_admin(admin_user, admin_pass)
                    if user and user.get("role") == "admin":
                        st.session_state.authenticated = True
                        st.session_state.user = user
                        st.session_state.user_role = "admin"
                        st.success("Admin authenticated successfully.")
                        st.rerun()
                    else:
                        st.error("Invalid administrator credentials. (Default demo: admin / admin123)")

    st.stop()


# ==============================================================================
# 2. ISOLATED PORTAL: CUSTOMER PORTAL (Strictly clean, retail-facing)
# ==============================================================================
if st.session_state.user_role == "customer":
    current_user = st.session_state.user or {}
    customer_name = current_user.get("full_name", "Valued Customer")
    customer_id = current_user.get("user_id", "")
    customer_email = current_user.get("email", "")

    # Sidebar: Isolated Customer Controls Only
    st.sidebar.markdown(f"### 👤 {customer_name}")
    st.sidebar.caption(f"Account ID: `{customer_id}`")
    if customer_email:
        st.sidebar.caption(f"📧 {customer_email}")

    # Voice Mode Toggle
    enable_voice = st.sidebar.toggle("🎙️ Enable Voice Assistant (TTS)", value=False)

    # Live Profile Progress Checklist
    st.sidebar.markdown("---")
    render_profile_sidebar(st.session_state.profile)

    # Session Reset & Logout
    st.sidebar.markdown("---")
    col_s1, col_s2 = st.sidebar.columns(2)
    with col_s1:
        if st.button("🔄 Reset", use_container_width=True, help="Reset the ongoing conversation and start fresh."):
            st.session_state.chat_history = [
                {"role": "assistant", "content": conversation_agent.get_greeting()}
            ]
            st.session_state.profile = {
                "user_id": customer_id,
                "name": customer_name,
                "email": customer_email,
                "phone": current_user.get("phone", "")
            }
            st.session_state.recommendation_result = None
            st.session_state.lead_reference_id = None
            st.session_state.last_sources = []
            st.session_state.form_submitted = False
            st.session_state.analysis_request = {}
            st.rerun()

    with col_s2:
        if st.button("🚪 Log Out", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.user_role = None
            st.session_state.profile = {}
            st.session_state.chat_history = [{"role": "assistant", "content": conversation_agent.get_greeting()}]
            st.session_state.recommendation_result = None
            st.session_state.lead_reference_id = None
            st.session_state.last_sources = []
            st.session_state.form_submitted = False
            st.session_state.analysis_request = {}
            st.rerun()

    # Main Customer Workspace
    render_header(
        title="CredAI Retail Bank &middot; Loan Advisor",
        subtitle="Conversational Loan Qualification, Policy Assistance, and Instant Pre-Approval"
    )

    # Missing API Key Warning (Informational Only)
    if not config.GROQ_API_KEY or config.GROQ_API_KEY == "your_groq_api_key_here":
        st.warning("ℹ️ **Demo Mode**: AI features are running in offline mode. Add a valid `GROQ_API_KEY` in `.env` for live Groq LLM conversations.")

    # Render Chat History
    chat_container = st.container()
    with chat_container:
        render_chat_panel(st.session_state.chat_history, enable_voice=enable_voice)
        if st.session_state.last_sources:
            render_sources_expander(st.session_state.last_sources)

    # User Chat Input
    user_input = st.chat_input("Ask a question, enter loan details, or inquire about bank policies...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Clear volatile analytical params from the previous turn
        st.session_state.analysis_request = {}

        # --- Step 1: PII Sanitization is handled inside conversation_agent / profile_extractor ---

        # --- Step 2: Profile Extraction (before LLM call so the agent sees updated profile) ---
        with st.spinner("Updating qualification profile..."):
            try:
                extracted_profile = profile_extractor.extract_profile(
                    chat_history=st.session_state.chat_history[-6:],
                    existing_profile=st.session_state.profile
                )
                extracted_profile["user_id"] = customer_id
                st.session_state.profile = extracted_profile
            except Exception as extract_err:
                logger.warning("Profile extraction error: %s", extract_err)

        # --- Step 3: Policy RAG Retrieval (keyword-only, no '?' trigger) ---
        rag_context = None
        if is_policy_question(user_input):
            with st.spinner("Consulting bank policy guidelines..."):
                try:
                    # Pass loan_category so ChromaDB can filter by category metadata
                    loan_cat = st.session_state.profile.get("loan_purpose")
                    retrieved_chunks = rag_retriever.retrieve_policy_context(
                        user_input, k=3, loan_category=loan_cat
                    )
                    rag_context = rag_retriever.format_context_for_prompt(retrieved_chunks)
                    st.session_state.last_sources = rag_retriever.get_sources_summary(retrieved_chunks)
                except Exception as rag_err:
                    logger.warning("RAG retrieval error: %s", rag_err)
                    st.session_state.last_sources = []
        else:
            st.session_state.last_sources = []

        # --- Step 4: Single LLM Response Call (uses freshly updated profile, windowed history) ---
        with st.spinner("AI Advisor is analyzing your input..."):
            try:
                assistant_reply = conversation_agent.get_agent_response(
                    chat_history=st.session_state.chat_history[-6:],
                    profile=st.session_state.profile,
                    rag_context=rag_context
                )
            except LLMClientError as client_err:
                logger.error("LLMClientError in chat loop: %s", client_err)
                assistant_reply = "Our AI advisor is temporarily unavailable — please try again in a moment."
            except Exception as unexpected:
                logger.error("Unexpected error in chat loop: %s", unexpected)
                assistant_reply = "I encountered an error processing your request. Please try again."

        st.session_state.chat_history.append({"role": "assistant", "content": assistant_reply})
        st.rerun()

    # Recommendation Flow Trigger
    completeness = profile_extractor.profile_completeness(st.session_state.profile)
    all_fields_gathered = all(completeness.values())

    if all_fields_gathered:
        st.success("✅ All essential financial parameters gathered. Recommendations are ready!")
    else:
        missing_count = sum(1 for v in completeness.values() if not v)
        st.info(f"ℹ️ Gathering financial profile: {missing_count} parameter(s) pending for complete evaluation.")

    # Recommendation Trigger Button
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    col_rec1, col_rec2, col_rec3 = st.columns([1, 2, 1])
    with col_rec2:
        if all_fields_gathered or st.session_state.recommendation_result is not None:
            btn_label = "🔄 Recalculate Recommendations" if st.session_state.recommendation_result else "🎯 Get My Recommendation"
            if st.button(btn_label, type="primary", use_container_width=True):
                with st.spinner("Analyzing eligibility and calculating optimal loan terms..."):
                    try:
                        rec_res = recommendation.get_recommendation(st.session_state.profile)
                        st.session_state.recommendation_result = rec_res
                        st.session_state.profile["recommendation_generated"] = True
                        st.rerun()
                    except Exception as rec_err:
                        st.error(f"Error computing recommendations: {rec_err}")

    # Render Recommendations if generated
    if st.session_state.recommendation_result is not None:
        st.markdown("---")
        render_recommendation_cards(st.session_state.recommendation_result)

        # Lead Submission & Contact Capture
        st.markdown("---")
        st.markdown("### 📝 Formalize Your Application & Book Callback")

        if st.session_state.lead_reference_id:
            st.markdown(
                f"""
                <div class="lead-success-card">
                    <h3>🎉 Application Successfully Submitted!</h3>
                    <p>Your pre-qualified application has been securely routed to our lending team.</p>
                    <div>Application Reference ID:</div>
                    <div class="lead-ref-number">{st.session_state.lead_reference_id}</div>
                    <p style="margin-top: 0.8rem; font-size: 0.95rem;">
                        A dedicated Relationship Manager will review your documentation and contact you within 
                        <strong>2 business days</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Prominent Download Loan Pre-Qualification PDF Button
            try:
                pdf_bytes = pdf_generator.generate_lead_summary_pdf(
                    profile_or_lead=st.session_state.profile,
                    recommendation_result=st.session_state.recommendation_result,
                    conversation_history=st.session_state.chat_history
                )
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                pdf_col1, pdf_col2, pdf_col3 = st.columns([1, 2, 1])
                with pdf_col2:
                    st.download_button(
                        label="📄 Download Loan Pre-Qualification PDF",
                        data=pdf_bytes,
                        file_name=f"CredAIBank_Loan_PreQualification_{st.session_state.lead_reference_id}.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True
                    )
            except Exception as pdf_err:
                logger.warning("Could not generate customer PDF summary: %s", pdf_err)
        else:
            with st.form("lead_conversion_form"):
                st.caption("Please confirm your contact details so our Relationship Manager can reach out:")
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    prefilled_name = st.session_state.profile.get("name") or current_user.get("full_name") or ""
                    cust_name = st.text_input("Full Name *", value=prefilled_name)
                with fc2:
                    prefilled_phone = st.session_state.profile.get("phone") or current_user.get("phone") or ""
                    cust_phone = st.text_input("Phone Number *", value=prefilled_phone)
                with fc3:
                    prefilled_email = st.session_state.profile.get("email") or current_user.get("email") or ""
                    cust_email = st.text_input("Email Address *", value=prefilled_email)

                consent_agreed = st.checkbox(
                    "I consent to being contacted by an authorized bank relationship manager regarding this loan enquiry.",
                    value=True
                )

                submit_btn = st.form_submit_button("🚀 Submit Application & Book Callback", type="primary", use_container_width=True)

                if submit_btn:
                    if not consent_agreed:
                        st.error("Please provide consent to allow our team to contact you.")
                    elif len(cust_name.strip()) < 2:
                        st.error("Please enter your full name (at least 2 characters).")
                    else:
                        phone_ok, clean_phone = auth.validate_phone(cust_phone, allow_demo=True)
                        if not phone_ok:
                            st.error(clean_phone)
                        else:
                            email_ok, clean_email = auth.validate_email(cust_email)
                            if not email_ok:
                                st.error(clean_email)
                            else:
                                # Update profile with validated contact info
                                st.session_state.profile["name"] = cust_name.strip()
                                st.session_state.profile["phone"] = clean_phone
                                st.session_state.profile["email"] = clean_email
                                st.session_state.profile["user_id"] = customer_id

                                top_rec = (
                                    st.session_state.recommendation_result["recommendations"][0]
                                    if st.session_state.recommendation_result.get("recommendations")
                                    else {}
                                )

                                # Calculate lead score
                                score = recommendation.calculate_lead_score(
                                    st.session_state.profile,
                                    st.session_state.recommendation_result
                                )
                                st.session_state.profile["lead_score"] = score
                                top_rec["lead_score"] = score

                                try:
                                    # 1. Create Lead in SQLite with customer user_id linking
                                    ref_id = db_handler.create_lead(st.session_state.profile, top_rec, user_id=customer_id)
                                    st.session_state.lead_reference_id = ref_id

                                    # 2. Persist all conversation turns linked to user_id
                                    current_stage = conversation_agent.determine_current_stage(st.session_state.profile)
                                    for turn in st.session_state.chat_history:
                                        db_handler.save_conversation_turn(
                                            lead_reference_id=ref_id,
                                            role=turn.get("role", "user"),
                                            message=turn.get("content", ""),
                                            stage=current_stage,
                                            user_id=customer_id
                                        )

                                    st.session_state.form_submitted = True
                                    st.rerun()
                                except Exception as db_err:
                                    st.error(f"Error persisting lead application: {db_err}")


# ==============================================================================
# 3. ISOLATED PORTAL: EXECUTIVE ADMIN DASHBOARD
# ==============================================================================
elif st.session_state.user_role == "admin":
    # Render strictly the executive portal
    render_admin_dashboard(user=st.session_state.user)
