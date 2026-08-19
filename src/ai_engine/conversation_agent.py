"""
Conversational Agent Module for LoanLead AI.

Guides customers through the 7-stage loan qualification lifecycle:
1. DISCOVERY           - identify loan purpose
2. PROFILE_COLLECTION  - collect income, EMI, employment type
3. ELIGIBILITY_ANALYSIS - collect amount / tenure; Python engine computes financials
4. RECOMMENDATION      - all parameters gathered; top products ready for display
5. COUNTER_OFFER       - top product ineligible; negotiation packages presented
6. LEAD_CONVERSION     - collect contact details (name, phone, email)
7. CALLBACK_BOOKING    - application submitted; schedule Relationship Manager follow-up

Key design principles:
- Unified Customer Intelligence Object (customer_context) assembled once per turn.
- Next-Best-Question engine: elicits exactly ONE missing field at a time.
- Zero LLM arithmetic: all EMI / DTI / max-loan figures come from the Python engine.
- Personalization mandate: every reply must reference >= 2 known customer facts.
- Strict commercial banking taxonomy (Education vs Personal loan separation).
- Persistent Negotiation and Re-Offering Engine ("Offer-on-Offer").
"""

import logging
from enum import Enum
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.ai_engine.classifier import classify_loan_intent
from src.ai_engine.llm_client import LLMClientError, get_completion, get_system_prompt
from src.ai_engine.pii_masker import mask_pii
from src.ai_engine.recommendation import (
    calculate_dti,
    calculate_emi,
    calculate_emi_schedule,
    calculate_max_loan_amount,
    calculate_tenure_for_target_emi,
    detect_negotiation_intent,
    generate_counter_offer,
    generate_negotiation_packages,
    get_negotiation_facts_for_prompt,
    normalize_category,
)
from src.ai_engine.profile_extractor import FIELD_PRIORITY_ORDER
from src.services.financial_service import (
    CATEGORY_BASE_RATES as _BASE_RATES,
    CATEGORY_MAX_TENURES as _MAX_TENURES,
    _normalize_indian_amount,
    parse_loan_amount,
    parse_target_emi,
    render_emi_result,
    render_emi_schedule,
    render_tenure_breach_with_alternatives,
    render_target_emi_tenure,
    render_dti_result,
    render_affordability,
    render_missing_inputs,
    resolve_rate_and_tenure,
    validate_calculation_inputs,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. CONVERSATION STAGE STATE MACHINE
# ==============================================================================

class ConversationStage(str, Enum):
    """
    Formal 7-stage conversation state machine for the loan qualification lifecycle.

    Inherits from ``str`` so that stage values can be used directly in
    f-strings, dict lookups, and database writes without calling ``.value``
    -- preserving full backward compatibility with app.py and db_handler callers
    that expect a plain string from ``determine_current_stage()``.
    """
    DISCOVERY            = "DISCOVERY"
    PROFILE_COLLECTION   = "PROFILE_COLLECTION"
    ELIGIBILITY_ANALYSIS = "ELIGIBILITY_ANALYSIS"
    RECOMMENDATION       = "RECOMMENDATION"
    COUNTER_OFFER        = "COUNTER_OFFER"
    LEAD_CONVERSION      = "LEAD_CONVERSION"
    CALLBACK_BOOKING     = "CALLBACK_BOOKING"


# Human-readable stage labels injected into the system prompt
STAGE_LABELS: Dict[str, str] = {
    ConversationStage.DISCOVERY:            "Discover - Identify Loan Purpose",
    ConversationStage.PROFILE_COLLECTION:   "Qualify - Collect Financial Profile",
    ConversationStage.ELIGIBILITY_ANALYSIS: "Specify - Collect Loan Parameters & Assess Eligibility",
    ConversationStage.RECOMMENDATION:       "Recommend - Present Top Loan Options",
    ConversationStage.COUNTER_OFFER:        "Counter-Offer - Negotiate Alternative Terms",
    ConversationStage.LEAD_CONVERSION:      "Convert - Capture Contact & Formalise Application",
    ConversationStage.CALLBACK_BOOKING:     "Book - Schedule Relationship Manager Callback",
}


# ==============================================================================
# 1b. INTENT TYPE CLASSIFICATION
# ==============================================================================

class IntentType(str, Enum):
    """
    Explicit intent types detected from the user message BEFORE stage evaluation.

    Transactional intents (EMI_CALCULATION, EMI_COMPARISON, TARGET_EMI_TENURE)
    are served immediately with Python math -- they bypass stage gates so a
    customer is never blocked from getting a calculation just because their
    Name or Phone hasn't been collected yet.

    Informational intents (POLICY_QUERY) trigger RAG retrieval.
    Lifecycle intents (PROFILE_UPDATE, ELIGIBILITY_CHECK, RECOMMENDATION,
    LEAD_CONVERSION) continue through the normal stage machine.
    """
    PROFILE_UPDATE        = "PROFILE_UPDATE"        # customer sharing profile data
    EMI_CALCULATION       = "EMI_CALCULATION"       # "what is my EMI for X at Y%"
    EMI_COMPARISON        = "EMI_COMPARISON"         # "compare 5yr vs 10yr EMI"
    EMI_SCHEDULE_REQUEST  = "EMI_SCHEDULE_REQUEST"  # "show EMI for 10 to 15 years"
    TARGET_EMI_TENURE     = "TARGET_EMI_TENURE"     # "what tenure gives me EMI of 5000"
    ELIGIBILITY_CHECK     = "ELIGIBILITY_CHECK"     # "am I eligible for X loan"
    POLICY_QUERY          = "POLICY_QUERY"          # "what is the prepayment penalty"
    RECOMMENDATION        = "RECOMMENDATION"        # "show me my loan options"
    LEAD_CONVERSION       = "LEAD_CONVERSION"       # "submit my application"


# ==============================================================================
# Regex patterns for robust tenure-range detection  (C4 fix)
# Catches any "X to Y years", "X-Y year", "X vs Y year" pattern dynamically
# without maintaining a hardcoded list of every possible range.
# ==============================================================================
# Regex patterns for robust tenure-range detection
# ==============================================================================
import re as _re_module

# Matches: "7 to 13 years", "10-15 year", "5 vs 15 yr", "5 through 20 years"
_TENURE_RANGE_RE = _re_module.compile(
    r"(\d{1,2})\s*(?:to|through|-|vs\.?|versus)\s*(\d{1,2})\s*(?:years?|yrs?)?",
    _re_module.I,
)

# Keyword patterns for non-range intents (evaluated after target-EMI and range checks)
_INTENT_PATTERNS: List[tuple] = [
    (IntentType.POLICY_QUERY,       ["prepay", "foreclose", "penalty", "policy", "rules", "document",
                                     "processing fee", "kyc", "turnaround", "what is dti",
                                     "moratorium", "co-applicant", "tax benefit", "80e"]),
    (IntentType.EMI_CALCULATION,    ["what is my emi", "calculate emi", "what would emi be",
                                     "how much emi", "monthly payment", "monthly installment",
                                     "how much per month", "what is the emi"]),
    (IntentType.EMI_COMPARISON,     ["compare", "vs ", "versus", "difference between",
                                     "which is better", "should i choose", "short tenure", "long tenure"]),
    (IntentType.ELIGIBILITY_CHECK,  ["am i eligible", "do i qualify", "can i get", "will i get",
                                     "eligibility", "qualify for", "approved for"]),
    (IntentType.RECOMMENDATION,     ["recommend", "show me options", "loan options", "best loan", "top loans",
                                     "which loan", "suggest", "what loan should i", "show loan"]),
    (IntentType.LEAD_CONVERSION,    ["submit", "apply now", "book callback", "confirm application",
                                     "finalise", "finalize", "proceed with"]),
]

# Next-Best-Question text for each missing field (strictly financial / loan parameters only)
_NBQ_QUESTIONS: Dict[str, str] = {
    "loan_purpose":     "what type of financing are you looking for today -- home, education, vehicle, business, personal, gold, or property equity?",
    "monthly_income":   "what is your gross monthly income? (For education loans, the co-applicant's / parent's income is equally acceptable.)",
    "employment_type":  "are you currently salaried, self-employed, a student, or a pensioner?",
    "existing_emi":     "do you have any existing monthly EMI obligations? If not, just say zero.",
    "requested_amount": "what loan amount are you looking to borrow?",
    "tenure_years":     "over how many years would you prefer to repay the loan?",
}

# _BASE_RATES and _MAX_TENURES are imported from src.services.financial_service


# ==============================================================================
# 1c. INTENT CLASSIFIER  (keyword heuristic + regex, zero LLM)
# ==============================================================================

def parse_tenure_range(user_message: str):
    """
    Extracts a (start_year, end_year) tuple from messages like:
      "EMI from 7 to 13 years", "calculate 10-15 year EMI", "compare 5 vs 20 years".
    Returns (start, end) tuple or (None, None) if no range found.
    """
    m = _TENURE_RANGE_RE.search(user_message)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (min(a, b), max(a, b))
    return (None, None)


def classify_intent(
    user_message: str,
    profile: Optional[Dict[str, Any]] = None,
) -> IntentType:
    """
    Classifies the user message into one of the IntentType values.

    Priority order:
      1. TARGET_EMI_TENURE: parsed target EMI amount in message, or explicit target EMI phrases
      2. Regex: tenure range detected (X to Y years) -> EMI_SCHEDULE_REQUEST or EMI_COMPARISON
      3. "schedule", "amortiz", "emi table", "repayment table" -> EMI_SCHEDULE_REQUEST
      4. Keyword patterns for remaining intents (POLICY_QUERY, EMI_CALCULATION, etc.)
      5. Fallback -> PROFILE_UPDATE

    No LLM call. No latency.
    """
    lowered = user_message.lower()

    # Priority 1: Target EMI tenure keywords or presence of target EMI amount
    target_emi_keywords = [
        "what tenure", "which tenure", "tenure for emi", "tenure for rs",
        "target emi", "achieve emi", "get emi of", "emi around",
        "can afford", "afford rs", "budget is", "keep emi below",
        "keep emi under", "my emi budget", "what tenure do i need",
        "tenure needed", "tenure required", "how many years to repay",
        "emi budget", "afford per month"
    ]
    target_emi_val = parse_target_emi(user_message)
    start, end = parse_tenure_range(lowered)

    # If target EMI is detected and message isn't a range/comparison request
    if target_emi_val is not None and start is None:
        return IntentType.TARGET_EMI_TENURE

    if any(kw in lowered for kw in target_emi_keywords):
        return IntentType.TARGET_EMI_TENURE

    # Priority 2: Regex tenure range -> EMI_SCHEDULE_REQUEST or EMI_COMPARISON
    if start is not None and end is not None:
        if any(kw in lowered for kw in ["compare", "vs", "versus", "vs.", "difference"]) and (end - start) < 6:
            return IntentType.EMI_COMPARISON
        return IntentType.EMI_SCHEDULE_REQUEST

    # Priority 3: Schedule/amortization keywords
    schedule_keywords = [
        "schedule", "amortiz", "emi table", "repayment table",
        "year range", "tenure range", "across tenure", "all tenures"
    ]
    if any(kw in lowered for kw in schedule_keywords):
        return IntentType.EMI_SCHEDULE_REQUEST

    # Priority 4: keyword patterns for remaining intents
    for intent_type, keywords in _INTENT_PATTERNS:
        if any(kw in lowered for kw in keywords):
            return intent_type

    return IntentType.PROFILE_UPDATE


def get_greeting() -> str:
    """
    Returns a warm, fixed opening greeting displayed when the chat first loads.
    Avoids an API round-trip and guarantees an instantaneous, consistent first impression.
    """
    return (
        "Hi! I'm your AI loan advisor at CredAI Bank. What are you planning to finance today -- "
        "university & higher education, a new home, an electric vehicle, personal needs, "
        "business expansion, gold, or property equity?"
    )


# ==============================================================================
# 2. STAGE DETERMINATION  (Backward-Compatible -- returns a plain string)
# ==============================================================================

def determine_current_stage(profile: Dict[str, Any]) -> str:
    """
    Deterministically maps the current customer profile to a ConversationStage.

    Returns the string value of the stage (e.g. "DISCOVERY") for full
    backward compatibility with app.py and db_handler callers that expect a
    plain Python string.

    Transition rules (evaluated in priority order):
        no loan_purpose               -> DISCOVERY
        missing income/EMI/employment -> PROFILE_COLLECTION
        missing amount/tenure         -> ELIGIBILITY_ANALYSIS
        no recommendation yet         -> RECOMMENDATION
        recommendations ready         -> LEAD_CONVERSION
        application submitted         -> CALLBACK_BOOKING
    """
    if not profile or not profile.get("loan_purpose"):
        return ConversationStage.DISCOVERY

    has_income     = profile.get("monthly_income")   not in (None, "")
    has_emi        = profile.get("existing_emi")     not in (None, "")
    has_employment = bool(profile.get("employment_type"))
    if not (has_income and has_emi and has_employment):
        return ConversationStage.PROFILE_COLLECTION

    has_amount = profile.get("requested_amount") not in (None, "")
    has_tenure = profile.get("tenure_years")     not in (None, "")
    if not (has_amount and has_tenure):
        return ConversationStage.ELIGIBILITY_ANALYSIS

    has_recommendation = bool(
        profile.get("recommended_product") or profile.get("recommendation_generated")
    )
    if not has_recommendation:
        return ConversationStage.RECOMMENDATION

    if profile.get("lead_reference_id") or profile.get("status") in ("Submitted", "Contacted", "Converted"):
        return ConversationStage.CALLBACK_BOOKING

    return ConversationStage.LEAD_CONVERSION


# ==============================================================================
# 3. NEXT-BEST-QUESTION ENGINE
# ==============================================================================

def determine_next_best_question(profile: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """
    Returns the highest-priority missing profile field and a ready-to-use
    question string for the LLM to ask.

    Iterates FIELD_PRIORITY_ORDER (imported from profile_extractor, the
    single source of truth) and returns the first field whose value is
    absent, empty-string, or an empty list.

    Returns None when all tracked fields are populated.

    Return shape:
        {"field": "monthly_income", "question": "what is your gross monthly income?"}
    """
    for field in FIELD_PRIORITY_ORDER:
        val = profile.get(field)
        if val is None or val == "" or val == []:
            question_text = _NBQ_QUESTIONS.get(
                field,
                f"could you provide your {field.replace('_', ' ')}?"
            )
            return {"field": field, "question": question_text}
    return None


# ==============================================================================
# 4. UNIFIED CUSTOMER INTELLIGENCE OBJECT
# ==============================================================================

def build_customer_context(
    profile: Dict[str, Any],
    stage: str,
    negotiation_intent: Optional[str] = None,
    loan_intent_data: Optional[Dict[str, Any]] = None,
    intent: Optional[str] = None,
    analysis_request: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Assembles a single structured customer_context dictionary that serves as
    the sole source of truth passed to the prompt builder.

    Sections
    --------
    profile
        Raw collected profile fields from st.session_state.profile.
    financials
        Python-computed numbers only. Keys present even when None so the
        prompt builder can check availability without KeyError.
    insights
        Conversational signals: negotiation intent, loan category, education flag.
    intent
        Detected IntentType string for the current turn.
    analysis_request
        Volatile turn-scoped parameters (comparison ranges, target EMI, etc.).
        Cleared each turn by app.py so they never accumulate in the persistent profile.
    stage
        Current ConversationStage string value.
    next_best_action
        {"field": str, "question": str} for the one field to elicit next,
        or None when the profile is complete.

    All financial arithmetic (EMI, DTI, max eligible amount) is performed here
    in Python. The LLM receives only pre-computed numbers and is explicitly
    instructed never to recalculate them.
    """
    income        = float(profile.get("monthly_income")   or 0.0)
    existing_emi  = float(profile.get("existing_emi")     or 0.0)
    req_amount    = float(profile.get("requested_amount") or 0.0)
    tenure        = int(profile.get("tenure_years")       or 0)
    loan_category = normalize_category(profile.get("loan_purpose"))

    applicable_rate = _BASE_RATES.get(loan_category, 10.25)
    max_tenure      = _MAX_TENURES.get(loan_category, 15)

    # Python-computed financials (populated only when sufficient data is present)
    base_emi:            Optional[float] = None
    base_dti:            Optional[float] = None
    max_eligible_amount: Optional[float] = None

    if income > 0 and req_amount > 0 and tenure > 0:
        base_emi = calculate_emi(req_amount, applicable_rate, tenure)
        base_dti = calculate_dti(income, existing_emi, base_emi)

    if income > 0:
        max_eligible_amount = calculate_max_loan_amount(
            income, existing_emi, applicable_rate, max_tenure
        )

    is_education = (
        loan_category == "Education Loan"
        or bool(loan_intent_data and loan_intent_data.get("is_education"))
    )

    return {
        "profile": profile,
        "financials": {
            "applicable_rate_pct": applicable_rate,
            "max_tenure_years":    max_tenure,
            "base_emi":            base_emi,
            "base_dti":            base_dti,
            "max_eligible_amount": max_eligible_amount,
        },
        "insights": {
            "negotiation_intent": negotiation_intent,
            "loan_category":      loan_category,
            "is_education_loan":  is_education,
        },
        "intent":           intent or IntentType.PROFILE_UPDATE,
        "analysis_request": analysis_request or {},
        "stage":            stage,
        "next_best_action": determine_next_best_question(profile),
    }


# ==============================================================================
# 5. PROMPT BUILDER  (receives unified customer_context)
# ==============================================================================

def build_stage_prompt(
    customer_context: Dict[str, Any],
    rag_context: Optional[str] = None,
) -> str:
    """
    Constructs the full stage-specific system prompt directive from the unified
    customer_context dictionary produced by build_customer_context().

    Enforced rules written into every prompt:
    * Personalization Mandate  -- >= 2 known customer facts must appear in each reply.
    * Zero LLM Arithmetic      -- LLM must never compute/estimate/round any financial figure.
    * Single-Question Focus    -- Only the next_best_action field is elicited per turn.
    * Persistent Negotiation   -- LLM must never end conversation on hesitation.
    """
    profile      = customer_context["profile"]
    financials   = customer_context["financials"]
    insights     = customer_context["insights"]
    stage        = customer_context["stage"]
    nba          = customer_context.get("next_best_action")

    negotiation_intent = insights.get("negotiation_intent")
    loan_category      = insights.get("loan_category", "Personal Loan")
    is_edu             = insights.get("is_education_loan", False)

    # -- Known Profile Block ---------------------------------------------------
    field_labels = {
        "name":                "Customer Name",
        "loan_purpose":        "Loan Purpose / Category",
        "employment_type":     "Employment Type",
        "monthly_income":      "Monthly Income (Rs.)",
        "existing_emi":        "Existing Monthly EMI (Rs.)",
        "requested_amount":    "Requested Loan Amount (Rs.)",
        "tenure_years":        "Tenure (Years)",
        "preferences":         "Customer Preferences",
        "phone":               "Phone Number",
        "email":               "Email Address",
        "recommended_product": "Recommended Product",
    }
    known_items = []
    for key, label in field_labels.items():
        val = profile.get(key)
        if val is not None and val != "" and val != []:
            known_items.append(f"  - {label}: {val}")
    known_str = (
        "\n".join(known_items)
        if known_items
        else "  (No profile fields collected yet -- this is the very first turn.)"
    )

    # -- Python-Computed Financials Block -------------------------------------
    fin_lines = [
        f"  - Applicable Interest Rate: {financials['applicable_rate_pct']}% p.a. "
        f"(max tenure for this category: {financials['max_tenure_years']} years)"
    ]
    if financials["base_emi"] is not None:
        fin_lines.append(f"  - Computed Monthly EMI: Rs.{financials['base_emi']:,.2f}")
    else:
        fin_lines.append("  - Computed Monthly EMI: (awaiting amount + tenure inputs)")
    if financials["base_dti"] is not None:
        fin_lines.append(f"  - Computed DTI Ratio: {financials['base_dti']:.1f}%")
    else:
        fin_lines.append("  - Computed DTI Ratio: (awaiting income + EMI + loan inputs)")
    if financials["max_eligible_amount"] is not None:
        fin_lines.append(
            f"  - Maximum Eligible Loan Amount: Rs.{financials['max_eligible_amount']:,.0f}"
        )
    financials_str = "\n".join(fin_lines)

    # -- Negotiation Levers (Python-computed) ----------------------------------
    negotiation_facts = get_negotiation_facts_for_prompt(profile)

    # -- Negotiation Alert Block -----------------------------------------------
    negotiation_alert = ""
    if negotiation_intent:
        trigger_label = {
            "price_sensitivity":     "PRICE SENSITIVITY / HIGH EMI CONCERN",
            "tenure_request":        "TENURE EXTENSION REQUEST",
            "higher_amount_request": "HIGHER LOAN AMOUNT REQUEST",
        }.get(negotiation_intent, negotiation_intent.upper())
        negotiation_alert = (
            f"\n[ACTIVE NEGOTIATION TRIGGER -- {trigger_label}]\n"
            "The customer has expressed hesitation, price sensitivity, or requested different terms.\n"
            "DO NOT end the conversation. Acknowledge their concern empathetically, then immediately\n"
            "present one of the pre-computed negotiation packages below using the exact figures provided.\n"
            "Never promise rates below official bank base rates.\n"
        )

    # -- Taxonomy Rules Block --------------------------------------------------
    if is_edu:
        taxonomy_rules = (
            "\n*** STRICT PRODUCT TAXONOMY: EDUCATION LOAN ACTIVATED ***\n"
            f"- Category: {loan_category} -- governed by Education Loan Policy (NOT a Personal Loan).\n"
            "- STUDY MORATORIUM: Repayment pauses for Course Duration + 6-12 months grace period.\n"
            "- MANDATORY CO-APPLICANT: Parent / Legal Guardian / Spouse income required.\n"
            "- SECTION 80E TAX BENEFIT: 100% interest deduction, no upper limit, up to 8 years.\n"
            "- Collateral: Unsecured up to Rs.7.5L (up to Rs.1.5Cr for Top-100 QS Global Universities).\n"
            "- NEVER suggest immediate monthly EMI repayments for university / college tuition."
        )
    else:
        taxonomy_rules = (
            f"\n*** STANDARD RETAIL FINANCING: {loan_category.upper()} ***\n"
            "- Immediate monthly EMI repayments begin from the next billing cycle (no study moratorium).\n"
            "- Assessed on single applicant income; Section 80E tax deduction does NOT apply."
        )

    # -- Next-Best-Action Directive --------------------------------------------
    if nba:
        nba_directive = (
            f"\n[NEXT BEST ACTION -- ONE QUESTION ONLY]\n"
            f"  Missing field : '{nba['field']}'\n"
            f"  Suggested ask : \"{nba['question']}\"\n"
            "Ask ONLY this single question in your response. Do NOT bundle multiple questions.\n"
            "Personalise the question by referencing at least one already-known fact first.\n"
        )
    else:
        nba_directive = (
            "\n[ALL TRACKED FIELDS COLLECTED]\n"
            "The profile is complete. Guide the customer toward the next stage action.\n"
        )

    # -- Python-Computed Analysis Results Block (EMI schedule / comparison) ----
    analysis_request = customer_context.get("analysis_request", {})
    analysis_block = _format_analysis_block(analysis_request)

    # -- Base Context ----------------------------------------------------------
    stage_label = STAGE_LABELS.get(stage, f"Stage: {stage}")
    base_context = (
        f"CURRENT CONVERSATION STAGE: [{stage_label}]\n"
        f"{negotiation_alert}"
        f"{taxonomy_rules}\n\n"
        "-------------------------------------------------------------------\n"
        f"KNOWN CUSTOMER PROFILE:\n{known_str}\n\n"
        "-------------------------------------------------------------------\n"
        "PYTHON-COMPUTED FINANCIALS  (WARNING: DO NOT RECALCULATE -- USE THESE EXACT FIGURES):\n"
        f"{financials_str}\n\n"
        "NEGOTIATION & AFFORDABILITY LEVERS (PYTHON-COMPUTED):\n"
        f"{negotiation_facts}\n"
        f"{analysis_block}"
        "-------------------------------------------------------------------\n"
        f"{nba_directive}\n"
        "-------------------------------------------------------------------\n"
        "CORE ADVISOR PRINCIPLES & COMPLIANCE GUARDRAILS:\n\n"
        "1. PERSONALIZATION MANDATE (CRITICAL):\n"
        "   - Every single response MUST explicitly name at least 2 known customer facts from the\n"
        "     'Known Customer Profile' block above (e.g. customer name, income figure, loan purpose,\n"
        "     tenure preference, EMI amount).\n"
        "   - Begin with a warm, personalised acknowledgment of what you already know before\n"
        "     asking the next question or presenting options.\n"
        "   - Example good opener: 'Given your Rs.75,000 monthly income and interest in a Home Loan,\n"
        "     I can confirm your maximum eligible amount is [use figure from Python Financials]...'\n\n"
        "2. ZERO LLM ARITHMETIC -- STRICTLY ENFORCED:\n"
        "   - EMI, DTI, maximum loan amount, and interest rate figures are pre-computed by the Python\n"
        "     engine and listed above under 'PYTHON-COMPUTED FINANCIALS'.\n"
        "   - Do NOT perform, approximate, estimate, round, or invent ANY financial calculation yourself.\n"
        "   - If a specific figure is not listed above, state: 'Once I have all inputs, our system\n"
        "     will compute the exact figure for you.'\n\n"
        "3. PERSISTENT NEGOTIATION & LEAD RETENTION ('Don't Let Them Go'):\n"
        "   - If the customer hesitates, expresses doubt, or asks for a lower EMI/rate, NEVER refuse\n"
        "     or end the conversation.\n"
        "   - Negotiate using the Python-computed packages above (tenure extension, right-sizing,\n"
        "     prime concession variants).\n"
        "   - Reassure them that a Relationship Manager can evaluate relationship-based rate\n"
        "     concessions (up to 0.25%) during application review.\n\n"
        "4. STRICT POLICY COMPLIANCE:\n"
        "   - Base rates: Home 8.15%, Education 8.45%, EV 8.65%, SME 9.25%, Personal 10.25%, Gold 7.50%.\n"
        "   - Max tenures: Home 30 yrs, Education 15-20 yrs, EV 7 yrs, Personal 5 yrs, LAP 20 yrs.\n"
        "   - DTI caps: Salaried 55%, Self-Employed 50%, Home & Education 60%.\n\n"
        "5. NEVER re-ask for a field already present in 'Known Customer Profile' above.\n\n"
        "6. Ask at most ONE focused question per turn (see 'Next Best Action' directive above).\n\n"
        "7. ZERO MATH LLM RULE: If an EMI schedule or comparison table is present above under\n"
        "   'PYTHON-COMPUTED ANALYSIS RESULTS', you MUST reproduce those exact figures in your reply.\n"
        "   Do NOT paraphrase, round differently, or invent alternative numbers.\n\n"
        "8. STRICT CONTACT PRIVACY MANDATE (ABSOLUTE):\n"
        "   - NEVER ask the customer for phone number, email address, postal address, or callback contact info in chat.\n"
        "   - Contact details are securely collected exclusively via the authenticated customer account and the\n"
        "     dedicated 'Formalize Your Application & Book Callback' form in the portal UI.\n"
        "   - Focus entirely on loan qualification, terms, policy rules, and recommendations."
    )

    # -- Stage-Specific Directive ----------------------------------------------
    if stage == ConversationStage.DISCOVERY:
        stage_instructions = (
            "STAGE DIRECTIVE [DISCOVERY]:\n"
            "Warmly greet the customer and identify their financing goal.\n"
            "Options: Education, Home, Vehicle/EV, Personal, Business, Gold, LAP, Special Micro.\n"
            "If the purpose is not yet stated, use the Next Best Action question above."
        )
    elif stage == ConversationStage.PROFILE_COLLECTION:
        missing_qualify = []
        if profile.get("monthly_income") in (None, ""):
            missing_qualify.append("monthly income")
        if profile.get("existing_emi") in (None, ""):
            missing_qualify.append("existing monthly EMI (0 if none)")
        if not profile.get("employment_type"):
            missing_qualify.append("employment type (Salaried / Self-Employed / Student)")
        missing_str = ", ".join(missing_qualify) or "remaining financial details"
        stage_instructions = (
            "STAGE DIRECTIVE [PROFILE_COLLECTION]:\n"
            f"Still missing: {missing_str}.\n"
            "Ask ONLY the single Next Best Action question above -- one field per turn.\n"
            "Briefly explain that this enables the system to compute the customer's highest\n"
            "eligible loan amount and lowest possible EMI.\n"
            "Do NOT ask for contact details (phone/email/address)."
        )
    elif stage == ConversationStage.ELIGIBILITY_ANALYSIS:
        missing_specify = []
        if profile.get("requested_amount") in (None, ""):
            missing_specify.append("desired loan amount")
        if profile.get("tenure_years") in (None, ""):
            missing_specify.append("preferred repayment tenure in years")
        missing_str = ", ".join(missing_specify) or "remaining loan parameters"
        stage_instructions = (
            "STAGE DIRECTIVE [ELIGIBILITY_ANALYSIS]:\n"
            f"Still needed: {missing_str}.\n"
            "Ask ONLY the single Next Best Action question above.\n"
            "If the customer asks about borrowing more or lowering their EMI, use the\n"
            "Python-computed Negotiation Levers above to propose compliant alternatives.\n"
            "Do NOT ask for contact details (phone/email/address)."
        )
    elif stage == ConversationStage.RECOMMENDATION:
        stage_instructions = (
            "STAGE DIRECTIVE [RECOMMENDATION]:\n"
            "All essential qualification parameters are gathered.\n"
            "Acknowledge the customer's profile (explicitly name their income and requested amount),\n"
            "then inform them that their Top 4 tailored loan recommendations are ready.\n"
            "Highlight: competitive rate, study moratorium (education loans), zero prepayment\n"
            "penalty after 12 EMIs, and flexible tenure options.\n"
            "Do NOT ask for phone number or email address."
        )
    elif stage == ConversationStage.COUNTER_OFFER:
        stage_instructions = (
            "STAGE DIRECTIVE [COUNTER_OFFER]:\n"
            "The top-matched product did not fully meet eligibility criteria.\n"
            "Present one or more of the pre-computed negotiation packages (Extended Tenure,\n"
            "Right-Sized Principal, Balance Transfer) using the exact figures above.\n"
            "Reassure the customer empathetically and keep the conversation moving toward a\n"
            "viable financing solution."
        )
    elif stage == ConversationStage.LEAD_CONVERSION:
        stage_instructions = (
            "STAGE DIRECTIVE [LEAD_CONVERSION]:\n"
            "All financial qualification details are gathered and loan recommendations are prepared.\n"
            "Guide the customer to review their matched loan recommendations and use the\n"
            "'Formalize Your Application & Book Callback' form below to book a consultation with their Relationship Manager.\n"
            "CRITICAL: Do NOT ask for phone number, email, or address in the chat message. Contact info is submitted via the UI form."
        )
    elif stage == ConversationStage.CALLBACK_BOOKING:
        stage_instructions = (
            "STAGE DIRECTIVE [CALLBACK_BOOKING]:\n"
            "The application has been submitted successfully.\n"
            "Warmly confirm the submission, reference the customer by name, and assure them that\n"
            "their dedicated Relationship Manager will contact them within 2 business days.\n"
            "Offer to answer any remaining questions about the loan process."
        )
    else:
        stage_instructions = (
            f"STAGE DIRECTIVE [{stage}]:\n"
            "Assist the customer professionally according to official bank lending rules."
        )

    return f"{base_context}\n\n{stage_instructions}"


# ==============================================================================
# 5b. ANALYSIS BLOCK FORMATTER  (deterministic prompt serialiser)
# ==============================================================================

def _format_analysis_block(analysis_request: Dict[str, Any]) -> str:
    """
    Serialises the Python-computed analysis_request payload into a
    formatted text block for direct injection into the LLM system prompt.

    Handles three payload types:
    * EMI schedule   (key: 'emi_schedule') -- full multi-tenure table
    * EMI comparison (key: 'comparison')   -- short vs long two-point table
    * Single EMI     (key: 'emi_result')   -- single-tenure point result
    * Target tenure  (key: 'tenure_for_target_emi') -- algebraic inversion

    Returns an empty string when analysis_request is empty so the caller
    does not inject a spurious blank section.
    """
    if not analysis_request:
        return ""

    lines: List[str] = []
    intent_label = analysis_request.get("intent_label", "Analysis")
    lines.append("-------------------------------------------------------------------")
    lines.append(f"PYTHON-COMPUTED ANALYSIS RESULTS [{intent_label}]")
    lines.append("(Reproduce these exact figures — DO NOT recalculate):")

    # ── Full EMI schedule (calculate_emi_schedule output) ─────────────────────
    if "emi_schedule" in analysis_request:
        sched_result = analysis_request["emi_schedule"]
        rows = sched_result.get("schedule", [])
        rate = sched_result.get("annual_rate", 0.0)
        cat  = sched_result.get("loan_category", "")
        lines.append(f"Principal: Rs.{sched_result.get('principal', 0):,.0f} | Rate: {rate}% p.a. | Category: {cat}")

        # Policy breach notice
        if sched_result.get("policy_breached"):
            lines.append(sched_result["breach_message"])

        if rows:
            has_dti = "dti_pct" in rows[0]
            if has_dti:
                lines.append(
                    f"{'Tenure':<10} {'Months':<8} {'Monthly EMI':>14} {'Total Interest':>16} {'Total Payable':>14} {'DTI %':>8}"
                )
                lines.append("-" * 74)
                for row in rows:
                    lines.append(
                        f"{row['tenure_years']:<10} {row['total_months']:<8} "
                        f"Rs.{row['monthly_emi']:>11,.2f} "
                        f"Rs.{row['total_interest']:>13,.2f} "
                        f"Rs.{row['total_payable']:>11,.2f} "
                        f"{row['dti_pct']:>7.1f}%"
                    )
            else:
                lines.append(
                    f"{'Tenure':<10} {'Months':<8} {'Monthly EMI':>14} {'Total Interest':>16} {'Total Payable':>14}"
                )
                lines.append("-" * 64)
                for row in rows:
                    lines.append(
                        f"{row['tenure_years']:<10} {row['total_months']:<8} "
                        f"Rs.{row['monthly_emi']:>11,.2f} "
                        f"Rs.{row['total_interest']:>13,.2f} "
                        f"Rs.{row['total_payable']:>11,.2f}"
                    )

    # ── Auto-pivot schedule (shown when initial category exceeded policy cap) ──
    if "emi_schedule_pivot" in analysis_request:
        pivot = analysis_request["emi_schedule_pivot"]
        pivot_cat  = analysis_request.get("auto_pivot_category", pivot.get("loan_category", ""))
        pivot_rate = analysis_request.get("auto_pivot_rate", pivot.get("annual_rate", 0.0))
        pivot_rows = pivot.get("schedule", [])
        lines.append(f"")
        lines.append(f"AUTO-PIVOT ALTERNATIVE [{pivot_cat} @ {pivot_rate}% p.a.] (COMPLIANT - present this to customer):")
        lines.append(f"Principal: Rs.{pivot.get('principal', 0):,.0f} | Rate: {pivot_rate}% p.a. | Category: {pivot_cat}")
        if pivot_rows:
            has_dti = "dti_pct" in pivot_rows[0]
            if has_dti:
                lines.append(
                    f"{'Tenure':<10} {'Months':<8} {'Monthly EMI':>14} {'Total Interest':>16} {'Total Payable':>14} {'DTI %':>8}"
                )
                lines.append("-" * 74)
                for row in pivot_rows:
                    lines.append(
                        f"{row['tenure_years']:<10} {row['total_months']:<8} "
                        f"Rs.{row['monthly_emi']:>11,.2f} "
                        f"Rs.{row['total_interest']:>13,.2f} "
                        f"Rs.{row['total_payable']:>11,.2f} "
                        f"{row['dti_pct']:>7.1f}%"
                    )
            else:
                lines.append(
                    f"{'Tenure':<10} {'Months':<8} {'Monthly EMI':>14} {'Total Interest':>16} {'Total Payable':>14}"
                )
                lines.append("-" * 64)
                for row in pivot_rows:
                    lines.append(
                        f"{row['tenure_years']:<10} {row['total_months']:<8} "
                        f"Rs.{row['monthly_emi']:>11,.2f} "
                        f"Rs.{row['total_interest']:>13,.2f} "
                        f"Rs.{row['total_payable']:>11,.2f}"
                    )

    # ── Simple two-point EMI comparison (legacy short/long pair) ─────────────
    elif "comparison" in analysis_request:
        for c in analysis_request["comparison"]:
            lines.append(
                f"  - {c['tenure_years']} year(s): Monthly EMI = Rs.{c['emi']:,.2f}"
            )

    # ── Single-tenure EMI result ──────────────────────────────────────────────
    if "emi_result" in analysis_request:
        lines.append(f"  - Computed EMI: Rs.{analysis_request['emi_result']:,.2f}")
    if "dti_result" in analysis_request:
        lines.append(f"  - Computed DTI: {analysis_request['dti_result']:.1f}%")

    # ── Target-EMI → tenure solve ─────────────────────────────────────────────
    if "tenure_for_target_emi" in analysis_request:
        t = analysis_request["tenure_for_target_emi"]
        if t.get("feasible"):
            lines.append(
                f"  - Tenure needed for target EMI of Rs.{analysis_request.get('target_emi_input', 0):,.0f}: "
                f"{t['tenure_months']} months ({t['tenure_years']} years) | "
                f"Actual EMI at that tenure: Rs.{t['actual_emi']:,.2f}"
            )
        else:
            lines.append(f"  - Target EMI tenure solve: {t.get('reason', 'Not feasible.')}")

    lines.append("-------------------------------------------------------------------")
    return "\n".join(lines) + "\n"


# ==============================================================================
# 6. AGENT TURN EXECUTION
# ==============================================================================

def run_agent_turn(
    user_message: str,
    chat_history: List[Dict[str, str]],
    profile: Dict[str, Any],
    rag_context: Optional[str] = None,
    analysis_request: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Executes one complete conversational turn:

    1. PII masking of the incoming user message
    2. **Intent classification** (keyword heuristic, no LLM) -- runs FIRST
    3. Loan intent classification (strict Education vs Personal taxonomy)
    4. Negotiation intent detection
    5. Deterministic stage computation via ConversationStage state machine
    6. Unified customer_context assembly (profile + Python financials + insights + NBQ + intent)
    7. Stage-specific system prompt construction from customer_context
    8. Single Groq LLM call -- no duplicate or speculative invocations

    Intent-Aware Context Switching
    --------------------------------
    Transactional intents (EMI_CALCULATION, EMI_COMPARISON, TARGET_EMI_TENURE)
    bypass stage gating:  the Python math results are injected into the action
    object and delivered immediately regardless of which stage the customer is in
    or which fields are still missing.  This prevents a customer from being
    blocked on "what is your name?" when they just asked for an EMI comparison.

    Name / Phone are only elicited at LEAD_CONVERSION, never before.
    """
    masked_message, _ = mask_pii(user_message)

    # ── Step 1: Classify intent BEFORE stage evaluation ─────────────────────
    detected_intent    = classify_intent(masked_message, profile)
    intent_data        = classify_loan_intent(masked_message, current_profile=profile)
    negotiation_intent = detect_negotiation_intent(masked_message)
    current_stage      = determine_current_stage(profile)

    # ── Step 2: Transactional intent short-circuit ───────────────────────────
    # For EMI/comparison/tenure-solve intents: compute Python results immediately

    # =====================================================================
    # Step 2: FINANCIAL INTENT SHORT-CIRCUIT
    # For financial calculation intents, Python computes and renders result
    # DIRECTLY. get_completion() is NEVER called for these intents.
    # =====================================================================

    FINANCIAL_BYPASS_INTENTS = {
        IntentType.EMI_CALCULATION,
        IntentType.EMI_COMPARISON,
        IntentType.EMI_SCHEDULE_REQUEST,
        IntentType.TARGET_EMI_TENURE,
    }

    loan_category  = normalize_category(profile.get("loan_purpose"))
    income         = float(profile.get("monthly_income")   or 0.0)
    existing_emi_v = float(profile.get("existing_emi")     or 0.0)
    req_amount     = float(profile.get("requested_amount") or 0.0)
    tenure_v       = int(profile.get("tenure_years")       or 0)

    # Extract principal from message if explicitly present (e.g. "20 lakh loan", "₹20L loan")
    msg_principal = parse_loan_amount(masked_message)
    if msg_principal and msg_principal > 0:
        req_amount = msg_principal
        profile["requested_amount"] = msg_principal

    # Extract tenure from message if explicitly present (e.g. "for 5 years")
    m_tenure = _re_module.search(r"\b(\d{1,2})\s*(?:years?|yrs?|yr)\b", masked_message, _re_module.I)
    if m_tenure and parse_tenure_range(masked_message) == (None, None):
        try:
            t_cand = int(m_tenure.group(1))
            if 1 <= t_cand <= 30:
                tenure_v = t_cand
                profile["tenure_years"] = tenure_v
        except ValueError:
            pass

    from src.database import db_handler as _db
    selected_product = profile.get("selected_product") or None
    rate_info = resolve_rate_and_tenure(profile, selected_product=selected_product, db_handler=_db)
    rate          = rate_info["rate"]
    max_tenure    = rate_info["max_tenure"]
    source_label  = rate_info["source_label"]
    is_indicative = rate_info["is_indicative"]

    if detected_intent in FINANCIAL_BYPASS_INTENTS:
        if detected_intent in (IntentType.EMI_SCHEDULE_REQUEST, IntentType.EMI_COMPARISON):
            val = validate_calculation_inputs(principal=req_amount if req_amount > 0 else None, rate=rate)
            if not val["valid"]:
                return render_missing_inputs(val["missing"], val["errors"])
            start_yr, end_yr = parse_tenure_range(masked_message)
            if start_yr is None:
                start_yr, end_yr = 1, max_tenure
            start_yr = max(1, int(start_yr))
            end_yr   = min(int(end_yr), max_tenure * 2)
            sched = calculate_emi_schedule(
                principal=req_amount, annual_rate=rate,
                start_year=start_yr, end_year=end_yr,
                monthly_income=income, existing_monthly_emi=existing_emi_v,
                loan_category=loan_category, max_tenure_override=max_tenure,
            )
            if sched["policy_breached"]:
                return render_tenure_breach_with_alternatives(
                    category=loan_category, requested_start=start_yr, requested_end=end_yr,
                    policy_cap=sched["policy_cap_years"], schedule_result=sched,
                    source_label=source_label, is_indicative=is_indicative,
                )
            return render_emi_schedule(sched, source_label, is_indicative)

        elif detected_intent == IntentType.EMI_CALCULATION:
            val = validate_calculation_inputs(
                principal=req_amount if req_amount > 0 else None, rate=rate,
                tenure_years=tenure_v if tenure_v > 0 else None,
            )
            if not val["valid"]:
                return render_missing_inputs(val["missing"], val["errors"])
            emi = calculate_emi(req_amount, rate, tenure_v)
            dti = calculate_dti(income, existing_emi_v, emi) if income > 0 else None
            return render_emi_result(
                principal=req_amount, annual_rate=rate, tenure_years=tenure_v,
                emi=emi, dti_pct=dti, income=income,
                source_label=source_label, is_indicative=is_indicative,
            )

        elif detected_intent == IntentType.TARGET_EMI_TENURE:
            target_emi = parse_target_emi(masked_message)
            if target_emi is None or target_emi <= 0:
                return (
                    "Please tell me your target monthly EMI. "
                    "For example: \"I want an EMI of ₹15,000 for a ₹20 lakh loan\" or \"What tenure gives me an EMI of ₹12,000?\""
                )
            if req_amount <= 0:
                return render_missing_inputs(["requested_amount"],
                    ["I need your desired loan amount to calculate the required tenure. For example: \"₹20 lakh loan\"."])
            if rate <= 0:
                return render_missing_inputs(["interest_rate"],
                    ["Interest rate could not be determined. Please select a loan product first."])

            result = calculate_tenure_for_target_emi(
                principal=req_amount,
                annual_rate_percent=rate,
                target_emi=target_emi,
                max_tenure_years=max_tenure,
            )
            return render_target_emi_tenure(
                result=result,
                principal=req_amount,
                target_emi=target_emi,
                annual_rate=rate,
                source_label=source_label,
                is_indicative=is_indicative,
                max_product_tenure=max_tenure,
            )

    # =====================================================================
    # Step 3: Non-financial intents -- proceed to LLM
    # =====================================================================
    ar = dict(analysis_request or {})

    customer_context = build_customer_context(
        profile=profile,
        stage=current_stage,
        negotiation_intent=negotiation_intent,
        loan_intent_data=intent_data,
        intent=detected_intent,
        analysis_request=ar,
    )

    stage_prompt = build_stage_prompt(
        customer_context=customer_context,
        rag_context=rag_context,
    )

    system_instruction = get_system_prompt(rag_context=rag_context, stage_prompt=stage_prompt)

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_instruction}]
    for turn in chat_history[-6:]:
        masked_content, _ = mask_pii(turn.get("content", ""))
        messages.append({"role": turn.get("role", "user"), "content": masked_content})
    messages.append({"role": "user", "content": masked_message})

    try:
        response = get_completion(messages=messages, temperature=0.3, max_tokens=800)
        return response.strip()
    except LLMClientError as err:
        logger.error("LLM call failed in run_agent_turn: %s", err)
        return (
            "I apologize, but our credit analysis service is momentarily delayed. "
            "Please proceed with submitting your financial profile details below."
        )

def get_agent_response(
    chat_history: List[Dict[str, str]],
    profile: Optional[Dict[str, Any]] = None,
    rag_context: Optional[str] = None,
) -> str:
    """
    Main entrypoint called by app.py to generate a conversational reply.

    Signature is intentionally unchanged for full backward compatibility.
    Extracts the latest user message from chat_history and delegates to
    run_agent_turn().
    """
    user_message = ""
    for msg in reversed(chat_history):
        if msg.get("role") == "user":
            user_message = msg.get("content", "")
            break

    return run_agent_turn(
        user_message=user_message,
        chat_history=chat_history,
        profile=profile or {},
        rag_context=rag_context,
    )
