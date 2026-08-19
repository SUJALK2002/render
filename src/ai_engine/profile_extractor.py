"""
Customer Profile Extraction Module for LoanLead AI.

Extracts, normalizes, and validates structured customer financial profile attributes
from running conversational chat history using Groq LLM JSON-mode, heuristic fallback parsing,
strict product intent classification (separating Education from Personal loans), and Pydantic v2.

Beyond core financial fields, also extracts conversational and preference insights:
  - customer_priority    : primary decision driver ("low EMI" / "fast approval" / "lowest interest" / etc.)
  - affordability_preference : EMI comfort signal ("flexible" / "fixed" / "minimum possible")
  - urgency              : time-pressure signal ("immediate" / "within a month" / "planning ahead" / "no rush")
  - financial_confidence : self-assessed confidence level ("high" / "medium" / "low")
"""

from decimal import Decimal
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError, field_validator

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.ai_engine.classifier import classify_loan_intent
from src.ai_engine.llm_client import LLMClientError, get_completion

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared field-priority ordering — imported by conversation_agent to drive
# the Next-Best-Question engine.  Keep this list in sync with CustomerProfile.
# ---------------------------------------------------------------------------
FIELD_PRIORITY_ORDER: list = [
    "loan_purpose",      # Stage gate 1: must know what they want
    "monthly_income",    # Stage gate 2: financial qualification
    "employment_type",   # Stage gate 2: employment check
    "existing_emi",      # Stage gate 2: debt burden
    "requested_amount",  # Stage gate 3: loan sizing
    "tenure_years",      # Stage gate 3: repayment horizon
]

# ---------------------------------------------------------------------------
# Canonical Loan-Type Map  (internal key layer — separate from the human-
# readable strings used by normalize_category(), DB columns, and the prompt
# builder, which are NOT changed here).
#
# Consumers of this map call normalize_loan_type() and receive one of the
# SCREAMING_SNAKE keys below.  Existing callers of normalize_category() are
# completely unaffected.
# ---------------------------------------------------------------------------
CANONICAL_LOAN_TYPE_MAP: Dict[str, str] = {
    # Home / Property
    "home loan":             "HOME_LOAN",
    "home":                  "HOME_LOAN",
    "housing loan":          "HOME_LOAN",
    "mortgage":              "HOME_LOAN",
    "flat":                  "HOME_LOAN",
    "apartment":             "HOME_LOAN",
    "plot":                  "HOME_LOAN",
    "construction":          "HOME_LOAN",
    "renovation":            "HOME_LOAN",
    "nri home":              "HOME_LOAN",
    # Personal
    "personal loan":         "PERSONAL_LOAN",
    "personal":              "PERSONAL_LOAN",
    "unsecured loan":        "PERSONAL_LOAN",
    "consumer loan":         "PERSONAL_LOAN",
    "medical":               "PERSONAL_LOAN",
    "wedding":               "PERSONAL_LOAN",
    "travel":                "PERSONAL_LOAN",
    "debt consolidation":    "PERSONAL_LOAN",
    # Auto / Vehicle
    "auto loan":             "AUTO_LOAN",
    "vehicle loan":          "AUTO_LOAN",
    "car loan":              "AUTO_LOAN",
    "car":                   "AUTO_LOAN",
    "vehicle":               "AUTO_LOAN",
    "ev loan":               "AUTO_LOAN",
    "electric vehicle":      "AUTO_LOAN",
    "bike loan":             "AUTO_LOAN",
    "two wheeler":           "AUTO_LOAN",
    "four wheeler":          "AUTO_LOAN",
    # Education
    "education loan":        "EDUCATION_LOAN",
    "education":             "EDUCATION_LOAN",
    "student loan":          "EDUCATION_LOAN",
    "study loan":            "EDUCATION_LOAN",
    "college":               "EDUCATION_LOAN",
    "university":            "EDUCATION_LOAN",
    "mba":                   "EDUCATION_LOAN",
    "overseas education":    "EDUCATION_LOAN",
    # Business
    "business loan":         "BUSINESS_LOAN",
    "business":              "BUSINESS_LOAN",
    "msme loan":             "BUSINESS_LOAN",
    "sme loan":              "BUSINESS_LOAN",
    "working capital":       "BUSINESS_LOAN",
    "startup":               "BUSINESS_LOAN",
    "commercial":            "BUSINESS_LOAN",
    # Gold
    "gold loan":             "GOLD_LOAN",
    "gold":                  "GOLD_LOAN",
    "jewel loan":            "GOLD_LOAN",
    "jewellery loan":        "GOLD_LOAN",
    # Loan Against Property
    "loan against property": "LAP_LOAN",
    "lap":                   "LAP_LOAN",
    "property equity":       "LAP_LOAN",
    "lease rental":          "LAP_LOAN",
    # Special / Micro
    "micro loan":            "MICRO_LOAN",
    "kisan":                 "MICRO_LOAN",
    "solar":                 "MICRO_LOAN",
    "special loan":          "MICRO_LOAN",
}

# Human-readable label for each canonical key (used in display / fallback messages)
CANONICAL_LOAN_TYPE_LABELS: Dict[str, str] = {
    "HOME_LOAN":      "Home Loan",
    "PERSONAL_LOAN":  "Personal Loan",
    "AUTO_LOAN":      "Vehicle Loan",
    "EDUCATION_LOAN": "Education Loan",
    "BUSINESS_LOAN":  "Business Loan",
    "GOLD_LOAN":      "Gold Loan",
    "LAP_LOAN":       "Loan Against Property",
    "MICRO_LOAN":     "Special / Micro-Loan",
    "UNKNOWN":        "Unknown",
}


def normalize_loan_type(val: Optional[str]) -> str:
    """
    Maps any free-form loan purpose string to a canonical SCREAMING_SNAKE key.

    This is an **internal** canonical layer.  It does NOT replace or modify
    ``normalize_category()`` (which returns human-readable strings for the DB,
    the prompt builder, and all existing callers).

    Lookup strategy (in order):
      1. Exact match in CANONICAL_LOAN_TYPE_MAP (case-insensitive).
      2. Substring match — returns the first key whose string appears in val.
      3. Returns ``"UNKNOWN"`` if no match is found.

    Parameters
    ----------
    val : str | None
        Raw loan purpose string from the customer profile or user message.

    Returns
    -------
    str
        One of: HOME_LOAN, PERSONAL_LOAN, AUTO_LOAN, EDUCATION_LOAN,
        BUSINESS_LOAN, GOLD_LOAN, LAP_LOAN, MICRO_LOAN, UNKNOWN.

    Examples
    --------
    >>> normalize_loan_type("I want a home loan")
    'HOME_LOAN'
    >>> normalize_loan_type("Vehicle Loan")
    'AUTO_LOAN'
    >>> normalize_loan_type(None)
    'UNKNOWN'
    """
    if not val:
        return "UNKNOWN"
    cleaned = str(val).strip().lower()
    # 1. Exact match
    if cleaned in CANONICAL_LOAN_TYPE_MAP:
        return CANONICAL_LOAN_TYPE_MAP[cleaned]
    # 2. Substring match (longest key first to avoid greedy short matches)
    for key in sorted(CANONICAL_LOAN_TYPE_MAP, key=len, reverse=True):
        if key in cleaned:
            return CANONICAL_LOAN_TYPE_MAP[key]
    return "UNKNOWN"


class CustomerProfile(BaseModel):
    """
    Structured customer profile schema capturing lead qualification attributes
    across 8 loan categories plus conversational and preference insights.

    Financial fields
    ----------------
    name, employment_type, monthly_income, existing_emi, loan_purpose,
    requested_amount, tenure_years, preferences, phone, email

    Conversational insight fields
    -----------------------------
    customer_priority        : primary decision driver stated or implied by customer
    affordability_preference : how the customer frames EMI comfort
    urgency                  : time-pressure signal for loan disbursement
    financial_confidence     : self-assessed financial understanding / confidence
    """
    # ── Core financial / qualification fields ─────────────────────────────────
    name: Optional[str] = None
    employment_type: Optional[Literal["Salaried", "Self-Employed", "Student", "Pensioner"]] = None
    monthly_income: Optional[float] = Field(default=None, ge=0)
    existing_emi: Optional[float] = Field(default=None, ge=0)
    loan_purpose: Optional[str] = None
    requested_amount: Optional[float] = Field(default=None, ge=0)
    tenure_years: Optional[int] = Field(default=None, ge=1, le=30)
    preferences: Optional[List[str]] = Field(default_factory=list)
    phone: Optional[str] = None
    email: Optional[str] = None

    # ── Conversational insight fields ─────────────────────────────────────────
    customer_priority: Optional[Literal[
        "low EMI",
        "fast approval",
        "lowest interest",
        "maximum loan amount",
        "flexible tenure",
        "minimal documentation",
        "tax benefit",
        "other",
    ]] = None

    affordability_preference: Optional[Literal[
        "minimum possible",
        "flexible",
        "fixed",
        "not specified",
    ]] = None

    urgency: Optional[Literal[
        "immediate",
        "within a month",
        "within 3 months",
        "planning ahead",
        "no rush",
    ]] = None

    financial_confidence: Optional[Literal[
        "high",
        "medium",
        "low",
    ]] = None

    @field_validator("preferences", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> List[str]:
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item) for item in v if item]
        return [str(v)]


EXTRACTION_SYSTEM_PROMPT = """
You are a high-precision financial data extraction engine for a commercial retail bank.
Your job is to extract customer profile attributes from the conversation history into a structured JSON object.

CRITICAL TAXONOMY RULES:
- If customer mentions "university", "college", "tuition", "study", "student", "degree", "MBA", "STEM", "fees", "abroad", set "loan_purpose": "Education Loan".
- If customer mentions "travel", "wedding", "general expenses", "shopping", "debt consolidation", "medical emergency", set "loan_purpose": "Personal Loan".
- If customer mentions "home", "flat", "apartment", "plot", "construction", "renovation", set "loan_purpose": "Home Loan".
- If customer mentions "vehicle", "car", "EV", "electric bike", "fleet", set "loan_purpose": "Vehicle Loan".
- If customer mentions "business", "commercial", "MSME", "startup", "working capital", "machinery", set "loan_purpose": "Business Loan".
- If customer mentions "gold", "jewellery", "SGB", "ornaments", set "loan_purpose": "Gold Loan".
- If customer mentions "LAP", "loan against property", "lease rental", "property equity", set "loan_purpose": "Loan Against Property".
- If customer mentions "micro", "kisan", "solar rooftop", "artisan", "disaster", set "loan_purpose": "Special / Micro-Loan".

TARGET SCHEMA:
{
  "name": string or null,
  "employment_type": "Salaried" | "Self-Employed" | "Student" | "Pensioner" | null,
  "monthly_income": number or null (Gross monthly income in plain Rupee numbers, >= 0),
  "existing_emi": number or null (Current monthly EMI obligations >= 0. Set 0 if customer states no debt),
  "loan_purpose": "Education Loan" | "Personal Loan" | "Home Loan" | "Vehicle Loan" | "Business Loan" | "Gold Loan" | "Loan Against Property" | "Special / Micro-Loan" | null,
  "requested_amount": number or null (Requested loan principal in plain Rupee numbers, >= 0),
  "tenure_years": integer or null (Preferred loan tenure in years, 1-30),
  "preferences": array of strings (e.g. ["low EMI", "course moratorium", "tax benefits"]),
  "phone": string or null (Customer 10-digit Indian phone number),
  "email": string or null,

  "customer_priority": one of ["low EMI", "fast approval", "lowest interest", "maximum loan amount", "flexible tenure", "minimal documentation", "tax benefit", "other"] or null,
  "affordability_preference": one of ["minimum possible", "flexible", "fixed", "not specified"] or null,
  "urgency": one of ["immediate", "within a month", "within 3 months", "planning ahead", "no rush"] or null,
  "financial_confidence": one of ["high", "medium", "low"] or null
}

CONVERSATIONAL INSIGHT DETECTION RULES:

customer_priority — infer from what the customer emphasises most:
  "low EMI"               : mentions "low EMI", "affordable EMI", "small installment", "manageable monthly"
  "fast approval"         : mentions "urgent", "quick", "fast", "immediately", "asap", "quick disbursal"
  "lowest interest"       : mentions "lowest rate", "best rate", "cheapest", "minimum interest"
  "maximum loan amount"   : mentions "maximum", "highest possible", "as much as I can get"
  "flexible tenure"       : mentions "flexible repayment", "choose my tenure", "prepay"
  "minimal documentation" : mentions "simple process", "less documents", "minimum paperwork"
  "tax benefit"           : mentions "tax", "80E", "deduction", "save tax"
  "other"                 : any other clearly stated priority
  null                    : no explicit priority mentioned

affordability_preference — infer from how they frame EMI comfort:
  "minimum possible" : mentions "lowest possible EMI", "minimum EMI", "reduce my EMI"
  "flexible"         : mentions "flexible", "can adjust", "willing to extend"
  "fixed"            : mentions "fixed amount", "predictable", "same every month"
  "not specified"    : no EMI preference expressed
  null               : topic not raised at all

urgency — infer from time language:
  "immediate"      : mentions "today", "this week", "right now", "urgently", "asap"
  "within a month" : mentions "this month", "next few weeks", "soon"
  "within 3 months": mentions "next quarter", "in a few months", "by [month name]"
  "planning ahead" : mentions "next year", "future", "planning", "considering"
  "no rush"        : mentions "no hurry", "just exploring", "whenever"
  null             : no time signal present

financial_confidence — infer from vocabulary and question style:
  "high"   : uses precise figures, knows DTI/ROI terms, asks policy-level questions
  "medium" : provides approximate numbers, asks for help comparing options
  "low"    : uses vague amounts, asks what EMI means, needs step-by-step guidance
  null     : insufficient signal to assess

INDIAN NUMBER CONVERSION RULES:
- 1k = 1000, 75k = 75000, 50k = 50000, 8k = 8000
- 1 lakh / 1L / 1 lac = 100000
- 12 lakh / 12L = 1200000
- 20 lakh / 20L = 2000000
- 50 lakh / 50L = 5000000
- 1 crore / 1Cr / 1.5Cr = 10000000 / 15000000

OUTPUT ONLY RAW JSON. Never invent or assume information not mentioned in the conversation.
"""


def _parse_indian_number(text: str) -> Optional[float]:
    """Helper to convert Indian monetary shorthand ('75k', '20L', '1.5Cr', '50,000') into float."""
    clean = text.strip().lower().replace(',', '').replace('₹', '').replace('rs.', '').replace('rs', '').strip()
    try:
        if 'cr' in clean or 'crore' in clean:
            num = re.findall(r'[\d.]+', clean)
            if num:
                return float(num[0]) * 10000000.0
        elif 'lakh' in clean or 'lac' in clean or clean.endswith('l'):
            num = re.findall(r'[\d.]+', clean)
            if num:
                return float(num[0]) * 100000.0
        elif 'k' in clean or 'thousand' in clean:
            num = re.findall(r'[\d.]+', clean)
            if num:
                return float(num[0]) * 1000.0
        else:
            num = re.findall(r'[\d.]+', clean)
            if num:
                val = float(num[0])
                return val
    except Exception:
        pass
    return None


def heuristic_fallback_extraction(chat_history: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Robust regex and rule-based heuristic extraction fallback when LLM is unavailable or times out.
    Covers both core financial fields and conversational insight fields.
    """
    user_texts = [msg.get("content", "") for msg in chat_history if msg.get("role") == "user"]
    combined_user_text = " ".join(user_texts).lower()
    latest_user_text = user_texts[-1] if user_texts else ""

    extracted: Dict[str, Any] = {
        "name": None,
        "employment_type": None,
        "monthly_income": None,
        "existing_emi": None,
        "loan_purpose": None,
        "requested_amount": None,
        "tenure_years": None,
        "preferences": [],
        "phone": None,
        "email": None,
        # Conversational insight fields
        "customer_priority": None,
        "affordability_preference": None,
        "urgency": None,
        "financial_confidence": None,
    }

    # 1. Product Intent Classification (Strict Taxonomy)
    intent_data = classify_loan_intent(combined_user_text)
    extracted["loan_purpose"] = intent_data["category"]

    # 2. Employment Type
    if "salaried" in combined_user_text or "job" in combined_user_text or "salary" in combined_user_text or "corporate" in combined_user_text:
        extracted["employment_type"] = "Salaried"
    elif "self-employed" in combined_user_text or "self employed" in combined_user_text or "business" in combined_user_text or "freelance" in combined_user_text:
        extracted["employment_type"] = "Self-Employed"
    elif "student" in combined_user_text:
        extracted["employment_type"] = "Student"
    elif "pension" in combined_user_text or "retired" in combined_user_text:
        extracted["employment_type"] = "Pensioner"

    # 3. Monthly Income
    income_matches = re.findall(r'(?:income|salary|earn|earning|make)\s*(?:is|of|around|approx)?\s*[:=]?\s*(?:₹|rs\.?)?\s*([\d,]+(?:\.\d+)?\s*(?:k|thousand|lakh|lac|l|cr|crore)?)', combined_user_text)
    if income_matches:
        val = _parse_indian_number(income_matches[-1])
        if val is not None and val > 0:
            extracted["monthly_income"] = val

    # 4. Existing EMI
    emi_matches = re.findall(r'(?:existing emi|current emi|existing debt|current debt|existing loan|paying emi of|monthly emi of|debt)\s*(?:is|of)?\s*[:=]?\s*(?:₹|rs\.?)?\s*([\d,]+(?:\.\d+)?\s*(?:k|thousand|lakh|lac|l|cr|crore)?)', combined_user_text)
    if emi_matches:
        val = _parse_indian_number(emi_matches[-1])
        if val is not None:
            extracted["existing_emi"] = val
    elif "no emi" in combined_user_text or "zero emi" in combined_user_text or "no existing debt" in combined_user_text or "no debt" in combined_user_text or "0 emi" in combined_user_text:
        extracted["existing_emi"] = 0.0

    # 5. Requested Loan Amount
    from src.services.financial_service import parse_loan_amount, parse_target_emi
    amt_val = parse_loan_amount(latest_user_text) or parse_loan_amount(combined_user_text)
    if amt_val is not None and amt_val >= 1000:
        extracted["requested_amount"] = amt_val
    else:
        amount_matches = re.findall(r'(?:loan of|amount of|need|require|borrow|looking for|principal of|sum of)\s*(?:₹|rs\.?)?\s*([\d,]+(?:\.\d+)?\s*(?:k|thousand|lakh|lac|l|cr|crore))', combined_user_text)
        if amount_matches:
            val = _parse_indian_number(amount_matches[-1])
            if val is not None and val >= 1000:
                extracted["requested_amount"] = val

    # Target EMI / Affordability detection
    target_emi_val = parse_target_emi(latest_user_text) or parse_target_emi(combined_user_text)
    if target_emi_val is not None and target_emi_val > 0:
        if not extracted.get("customer_priority"):
            extracted["customer_priority"] = "low EMI"
        if not extracted.get("affordability_preference"):
            extracted["affordability_preference"] = "minimum possible"

    # 6. Tenure Years
    tenure_matches = re.findall(r'(\d+)\s*(?:years?|yrs?|yr)\b', combined_user_text)
    if tenure_matches:
        try:
            t = int(tenure_matches[-1])
            if 1 <= t <= 30:
                extracted["tenure_years"] = t
        except ValueError:
            pass

    # Note: Contact information (phone, email, address) is NEVER extracted from
    # chat messages; customer account / structured form is the authoritative source.

    # 7. customer_priority — keyword-based detection
    ct = combined_user_text
    if re.search(
        r'low(?:er|est)?\s*(?:\w+\s+)?emi'      # low/lower/lowest [word] emi
        r'|affordable\s*(?:emi|install)'          # affordable emi / affordable installment
        r'|small\s*install'                        # small installment
        r'|manageable\s*monthly',                 # manageable monthly
        ct
    ):
        extracted["customer_priority"] = "low EMI"
    elif re.search(r'quick(?:ly)?|fast\s*approv|urgent|asap|immediate(?:ly)?|quick\s*disbursal', ct):
        extracted["customer_priority"] = "fast approval"
    elif re.search(r'lowest\s*(?:interest|rate)|best\s*rate|cheapest|minimum\s*interest', ct):
        extracted["customer_priority"] = "lowest interest"
    elif re.search(r'maximum\s*(?:loan|amount)|highest\s*possible|as\s*much\s*as\s*(?:i\s*can|possible)', ct):
        extracted["customer_priority"] = "maximum loan amount"
    elif re.search(r'flexible\s*(?:repay|tenure)|prepay|foreclose', ct):
        extracted["customer_priority"] = "flexible tenure"
    elif re.search(r'less\s*document|minimal\s*paper|simple\s*process|minimum\s*paperwork', ct):
        extracted["customer_priority"] = "minimal documentation"
    elif re.search(r'\btax\b|80e|deduction|save\s*tax', ct):
        extracted["customer_priority"] = "tax benefit"

    # 9. affordability_preference
    if re.search(
        r'minimum\s*(?:possible\s*)?emi'          # minimum [possible] emi
        r'|low(?:er|est)?\s*(?:\w+\s+)?emi'       # low/lower/lowest [word] emi
        r'|lowest\s*possible'                      # lowest possible
        r'|reduce\s*(?:my\s*)?emi'                # reduce [my] emi
        r'|minimum\s*possible',                    # minimum possible (standalone)
        ct
    ):
        extracted["affordability_preference"] = "minimum possible"
    elif re.search(r'flexible|can\s*adjust|willing\s*to\s*extend|extend\s*tenure', ct):
        extracted["affordability_preference"] = "flexible"
    elif re.search(r'fixed\s*(?:emi|amount|payment)|same\s*every\s*month|predictable', ct):
        extracted["affordability_preference"] = "fixed"
    elif re.search(r'emi|installment|repay', ct):
        # Topic raised but no clear preference
        extracted["affordability_preference"] = "not specified"

    # 10. urgency — time-signal detection
    if re.search(r'\btoday\b|this\s*week|right\s*now|urgent(?:ly)?|asap|immediately', ct):
        extracted["urgency"] = "immediate"
    elif re.search(r'this\s*month|next\s*few\s*weeks?|very\s*soon|in\s*a\s*(?:few\s*)?week', ct):
        extracted["urgency"] = "within a month"
    elif re.search(r'next\s*quarter|in\s*a\s*few\s*months?|by\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)', ct):
        extracted["urgency"] = "within 3 months"
    elif re.search(r'next\s*year|planning|future|considering|eventually', ct):
        extracted["urgency"] = "planning ahead"
    elif re.search(r'no\s*hurry|just\s*exploring|whenever|no\s*rush', ct):
        extracted["urgency"] = "no rush"

    # 11. financial_confidence — vocabulary signal detection
    high_conf_signals = re.search(
        r'\bdti\b|debt.to.income|roi\b|return\s*on|basis\s*point|credit\s*score|cibil|\bloan.to.value\b|\bltv\b'
        r'|processing\s*fee|prepayment\s*penalty|moratorium|floating\s*rate|fixed\s*rate',
        ct
    )
    low_conf_signals = re.search(
        r'what\s*is\s*emi|how\s*does\s*emi\s*work|i\s*don.t\s*understand|confused|can\s*you\s*explain'
        r'|what\s*does\s*that\s*mean|not\s*sure\s*what|help\s*me\s*understand',
        ct
    )
    if high_conf_signals and not low_conf_signals:
        extracted["financial_confidence"] = "high"
    elif low_conf_signals:
        extracted["financial_confidence"] = "low"
    elif re.search(r'approximately|around|roughly|about\s*(?:₹|rs)', ct):
        extracted["financial_confidence"] = "medium"

    return extracted


def extract_profile(
    chat_history: List[Dict[str, str]],
    current_profile: Optional[Dict[str, Any]] = None,
    existing_profile: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Extracts customer profile attributes from chat history incrementally.
    Combines LLM structured JSON generation with deterministic classifier anchor rules
    and heuristic fallback for all financial and conversational insight fields.

    Merge Memory Safeguard
    ----------------------
    All keys from existing_profile (including conversational insight fields and any
    future custom fields) are carried forward into the result.  A previously captured
    field is NEVER erased -- new extraction results can only ADD or UPDATE values,
    never remove them.

    Merge precedence (lowest to highest):
        existing_profile  <-  heuristic_dict  <-  extracted_dict (LLM)
    Intent Classifier overrides loan_purpose when confidence >= 0.9.
    """
    input_profile = current_profile or existing_profile or {}

    # ── Base template: seed with ALL known schema fields ─────────────────────
    base_profile: Dict[str, Any] = {
        "name": None,
        "employment_type": None,
        "monthly_income": None,
        "existing_emi": None,
        "loan_purpose": None,
        "requested_amount": None,
        "tenure_years": None,
        "preferences": [],
        "phone": None,
        "email": None,
        # Conversational insight fields
        "customer_priority": None,
        "affordability_preference": None,
        "urgency": None,
        "financial_confidence": None,
    }

    # ── Non-destructive seed from existing_profile ────────────────────────────
    # Copy ALL keys from input_profile, not just those pre-declared in base_profile.
    # This ensures custom keys (e.g. user_id, recommendation_generated, lead_score)
    # and future insight fields are never silently dropped.
    if input_profile:
        for k, v in input_profile.items():
            if v is not None:
                base_profile[k] = v

    if not chat_history:
        return base_profile



    user_text_combined = " ".join(
        [m.get("content", "") for m in chat_history if m.get("role") == "user"]
    ).lower()

    # Apply strict Intent Classifier
    intent_info = classify_loan_intent(user_text_combined, current_profile=base_profile)
    classified_category = intent_info["category"]

    # ── LLM extraction (primary path) ────────────────────────────────────────
    extracted_dict: Dict[str, Any] = {}
    try:
        # Cap transcript to last 4 turns and truncate long messages (e.g. EMI schedule
        # tables injected by the assistant) so JSON-mode never hits the token ceiling.
        _MAX_TURNS = 4
        _MAX_MSG_CHARS = 400
        capped_history = chat_history[-_MAX_TURNS:]
        formatted_transcript = []
        for msg in capped_history:
            role    = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            # Truncate long assistant messages (schedules/tables) to first 400 chars
            if role == "Assistant" and len(content) > _MAX_MSG_CHARS:
                content = content[:_MAX_MSG_CHARS] + " ...[truncated for extraction]"
            formatted_transcript.append(f"{role}: {content}")
        transcript_text = "\n".join(formatted_transcript)

        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract profile data from this transcript:\n\n{transcript_text}"}
        ]
        raw_response = get_completion(
            messages=messages,
            temperature=0.1,
            max_tokens=1500,  # ensures full JSON object fits without truncation
            response_format={"type": "json_object"}
        )
        parsed_json = json.loads(raw_response)
        validated = CustomerProfile(**parsed_json)
        extracted_dict = validated.model_dump(exclude_none=True)
    except Exception as err:
        logger.warning("LLM extraction failed or timed out (%s), applying heuristic extraction.", err)
        extracted_dict = heuristic_fallback_extraction(chat_history)

    # ── Heuristic pass (catches anything LLM missed, especially insight fields)
    heuristic_dict = heuristic_fallback_extraction(chat_history)

    # ── Merge: base_profile <- heuristic_dict <- extracted_dict ──────────────
    # Start from base_profile which already contains all existing_profile keys.
    merged = dict(base_profile)

    # Resolve loan_purpose with Intent Classifier as the highest authority
    if intent_info.get("confidence", 0.0) >= 0.9:
        merged["loan_purpose"] = classified_category
    elif extracted_dict.get("loan_purpose"):
        merged["loan_purpose"] = extracted_dict["loan_purpose"]
    elif heuristic_dict.get("loan_purpose"):
        merged["loan_purpose"] = heuristic_dict["loan_purpose"]

    # Apply heuristic results first (lower priority), then LLM results (higher priority).
    # Only non-empty values overwrite; None / "" / [] never erase an existing value.
    for source in (heuristic_dict, extracted_dict):
        for k, v in source.items():
            if v is None or v == "" or v == []:
                continue  # never overwrite a populated field with an empty value
            if k == "loan_purpose" and intent_info.get("confidence", 0.0) >= 0.9:
                continue  # preserve strict classifier intent
            # Only update if the merged slot is currently empty
            # (LLM pass runs second so it can still overwrite heuristic values)
            merged[k] = v

    return merged


def profile_completeness(profile: Dict[str, Any]) -> Dict[str, bool]:
    """
    Returns a dict mapping required core qualification fields to their boolean presence status.
    Core fields: loan_purpose, monthly_income, existing_emi, employment_type, requested_amount, tenure_years.
    """
    return {
        "loan_purpose": bool(profile.get("loan_purpose")),
        "monthly_income": profile.get("monthly_income") is not None and profile.get("monthly_income") != "" and float(profile.get("monthly_income", 0)) > 0,
        "existing_emi": profile.get("existing_emi") is not None and profile.get("existing_emi") != "",
        "employment_type": bool(profile.get("employment_type")),
        "requested_amount": profile.get("requested_amount") is not None and profile.get("requested_amount") != "" and float(profile.get("requested_amount", 0)) > 0,
        "tenure_years": profile.get("tenure_years") is not None and profile.get("tenure_years") != "" and int(profile.get("tenure_years", 0)) > 0,
    }


def validate_numeric_profile_fields(profile):
    """
    Validates and normalises all numeric profile fields. (C7 fix)

    Prevents silent 0.0 defaults from reaching the calculation engine.
    - Type-checks monthly_income, existing_emi, requested_amount, tenure_years.
    - Applies positivity/range constraints.
    - Returns a validated COPY; never mutates input.
    - Sets validated["_validation_errors"] = list[str].
    - Bad values become None (not 0), so validate_calculation_inputs() detects them.
    """
    validated = dict(profile)
    errors = []

    # monthly_income: positive number
    raw = profile.get("monthly_income")
    if raw is not None and raw != "":
        try:
            v = float(str(raw).replace(",", "").replace("\u20b9", "").strip())
            if v <= 0:
                errors.append("Monthly income must be greater than zero.")
                validated["monthly_income"] = None
            else:
                validated["monthly_income"] = v
        except (ValueError, TypeError):
            errors.append(f"Monthly income '{raw}' is not a valid number.")
            validated["monthly_income"] = None

    # existing_emi: non-negative
    raw = profile.get("existing_emi")
    if raw is not None and raw != "":
        try:
            v = float(str(raw).replace(",", "").replace("\u20b9", "").strip())
            if v < 0:
                errors.append("Existing EMI cannot be negative.")
                validated["existing_emi"] = None
            else:
                validated["existing_emi"] = v
        except (ValueError, TypeError):
            errors.append(f"Existing EMI '{raw}' is not a valid number.")
            validated["existing_emi"] = None

    # requested_amount: positive, >= 1000
    raw = profile.get("requested_amount")
    if raw is not None and raw != "":
        try:
            v = float(str(raw).replace(",", "").replace("\u20b9", "").replace("Rs", "").strip())
            if v <= 0:
                errors.append("Requested loan amount must be greater than zero.")
                validated["requested_amount"] = None
            elif v < 1000:
                errors.append(f"Requested amount Rs.{v:,.0f} is below minimum Rs.1,000.")
                validated["requested_amount"] = None
            else:
                validated["requested_amount"] = v
        except (ValueError, TypeError):
            errors.append(f"Requested amount '{raw}' is not a valid number.")
            validated["requested_amount"] = None

    # tenure_years: integer in [1, 30]
    raw = profile.get("tenure_years")
    if raw is not None and raw != "":
        try:
            v = int(float(str(raw).strip()))
            if v < 1:
                errors.append("Loan tenure must be at least 1 year.")
                validated["tenure_years"] = None
            elif v > 30:
                errors.append(f"Tenure of {v} years is unusually high; maximum supported is 30 years.")
                validated["tenure_years"] = v  # kept, schedule engine will enforce product cap
            else:
                validated["tenure_years"] = v
        except (ValueError, TypeError):
            errors.append(f"Tenure '{raw}' is not a valid number of years.")
            validated["tenure_years"] = None

    validated["_validation_errors"] = errors
    return validated
