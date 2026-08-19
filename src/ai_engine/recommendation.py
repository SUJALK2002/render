"""
Recommendation and Financial Business Logic Module for LoanLead AI.

Provides deterministic calculation of reducing-balance EMI, DTI ratios,
Top-4 product ranking across 8 major categories (80+ sub-type variants),
intelligent category normalization, cross-category fallback counter-offers,
persistent negotiation packages ("Offer-on-Offer"), and deterministic lead scoring.
Uses Groq LLM solely for natural language explanation generation.

Source-of-Truth Guarantees
--------------------------
* calculate_emi()      : standard reducing-balance formula -- 100% Python, no LLM.
* calculate_dti()      : total-debt / income -- 100% Python, no LLM.
* generate_counter_offer() : always fires when DTI > product threshold (default 55%).
* get_structured_recommendation() : returns a clean JSON-serializable dict for
  injection into customer_context["financials"] and sidebar rendering.
"""

from decimal import Decimal
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import DTI_THRESHOLD
from src.database import db_handler
from src.ai_engine.llm_client import LLMClientError, get_completion
from src.ai_engine.profile_extractor import profile_completeness

logger = logging.getLogger(__name__)

# Canonical Category Definitions
CANONICAL_CATEGORIES = [
    "Personal Loan",
    "Home Loan",
    "Education Loan",
    "Vehicle Loan",
    "Business Loan",
    "Gold Loan",
    "Loan Against Property",
    "Special / Micro-Loan"
]


def normalize_category(purpose: Optional[str]) -> str:
    """
    Normalizes free-form customer loan purpose text into one of the 8 canonical categories.
    """
    if not purpose or not str(purpose).strip():
        return "Personal Loan"

    p = str(purpose).strip().lower()

    if any(w in p for w in ["edu", "study", "student", "mba", "stem", "degree", "course", "college", "univ", "tuition", "school", "pilot", "mbbs"]):
        return "Education Loan"
    elif any(w in p for w in ["home", "house", "housing", "mortgage", "flat", "apartment", "plot", "construction", "renovat", "nri"]):
        return "Home Loan"
    elif any(w in p for w in ["vehic", "car", "auto", "ev", "bike", "scooter", "two wheeler", "4w", "four wheeler", "taxi", "fleet", "rideshare"]):
        return "Vehicle Loan"
    elif any(w in p for w in ["biz", "business", "commercial", "msme", "sme", "working cap", "startup", "invoice", "machinery", "trade", "vendor", "pos"]):
        return "Business Loan"
    elif any(w in p for w in ["gold", "jewel", "sgb", "ornament", "bullion", "sovereign"]):
        return "Gold Loan"
    elif any(w in p for w in ["lap", "against property", "mortgage property", "lrd", "lease rental", "property equity"]):
        return "Loan Against Property"
    elif any(w in p for w in ["micro", "kisan", "kcc", "artisan", "solar", "disaster", "flood", "gig", "freelance", "special", "handloom"]):
        return "Special / Micro-Loan"
    elif any(w in p for w in ["person", "unsecured", "debt", "medical", "wedding", "travel", "lifestyle", "consolidat", "emergency"]):
        return "Personal Loan"

    return "Personal Loan"


def calculate_lead_score(profile: Dict[str, Any], recommendation_result: Optional[Dict[str, Any]] = None) -> str:
    """
    Calculates deterministic lead score:
    - 'Hot': profile fully complete AND top product eligible == True AND DTI < 40.0%
    - 'Warm': eligible == True with DTI between 40.0% and 55.0%, OR profile mostly complete (>= 4 core fields)
    - 'Cold': not eligible or profile incomplete
    """
    comp = profile_completeness(profile)
    filled_count = sum(1 for is_filled in comp.values() if is_filled)
    is_fully_complete = filled_count == len(comp)

    top_product: Dict[str, Any] = {}
    if recommendation_result:
        recs = recommendation_result.get("recommendations", [])
        if recs:
            top_product = recs[0]

    is_eligible = top_product.get("eligible", False)
    dti = float(top_product.get("dti", 999.0))
    threshold_percent = float(DTI_THRESHOLD) * 100.0

    if is_fully_complete and is_eligible and dti < 40.0:
        return "Hot"
    elif is_eligible and 40.0 <= dti <= threshold_percent:
        return "Warm"
    elif filled_count >= 4 and not is_eligible:
        return "Warm"
    else:
        return "Cold"


def calculate_emi(principal: float, annual_rate_percent: float, tenure_years: int) -> float:
    """
    Calculates the Equated Monthly Installment (EMI) using the standard
    **reducing-balance** (diminishing-balance) formula -- identical to RBI-mandated
    amortisation used across all scheduled commercial banks in India.

    Formula
    -------
        r = annual_rate_percent / 12 / 100        # monthly interest rate
        n = tenure_years * 12                     # total monthly installments
        EMI = P * r * (1 + r)^n / ((1 + r)^n - 1)

    Special case: r == 0 (zero-interest loan)
        EMI = P / n

    Parameters
    ----------
    principal : float
        Loan principal in Indian Rupees (>= 0).
    annual_rate_percent : float
        Annual interest rate as a percentage (e.g. 8.15 for 8.15% p.a.).
    tenure_years : int
        Loan tenure in years (>= 1).

    Returns
    -------
    float
        Monthly EMI rounded to exactly 2 decimal places.
        Returns 0.0 if principal or tenure is non-positive.
    """
    if principal <= 0 or tenure_years <= 0:
        return 0.0

    r = (annual_rate_percent / 12.0) / 100.0
    n = int(tenure_years * 12)

    if r == 0:
        return round(principal / n, 2)

    emi = principal * r * ((1.0 + r) ** n) / (((1.0 + r) ** n) - 1.0)
    return round(emi, 2)


def validate_emi_formula() -> Dict[str, Any]:
    """
    Self-test that verifies the reducing-balance EMI formula against a known
    RBI benchmark case.

    Benchmark: Rs.10,00,000 @ 8.0% p.a. for 20 years
        Expected EMI ~ Rs.8,364.40  (standard amortisation table)

    Returns
    -------
    dict with keys: passed (bool), computed_emi (float), expected_emi (float),
    delta (float), formula (str).
    """
    test_principal   = 1_000_000.0
    test_rate        = 8.0
    test_tenure      = 20
    expected_emi     = 8364.40   # RBI amortisation reference
    tolerance        = 1.0       # within Re.1 is acceptable

    computed = calculate_emi(test_principal, test_rate, test_tenure)
    delta    = abs(computed - expected_emi)
    passed   = delta <= tolerance

    if not passed:
        logger.error(
            "EMI formula validation FAILED: computed=%.2f expected=%.2f delta=%.4f",
            computed, expected_emi, delta
        )
    else:
        logger.debug("EMI formula validation passed: computed=%.2f delta=%.4f", computed, delta)

    return {
        "passed":       passed,
        "computed_emi": computed,
        "expected_emi": expected_emi,
        "delta":        round(delta, 4),
        "formula":      "EMI = P * r * (1+r)^n / ((1+r)^n - 1)  [reducing balance]",
    }


def calculate_emi_schedule(
    principal: float,
    annual_rate: float,
    start_year: int,
    end_year: int,
    monthly_income: float = 0.0,
    existing_monthly_emi: float = 0.0,
    loan_category: Optional[str] = None,
    max_tenure_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Deterministic EMI Schedule Engine — ZERO LLM ARITHMETIC GUARANTEE.

    Computes the reducing-balance EMI for every integer tenure year in
    ``[start_year, end_year]`` using the standard RBI-mandated formula:

        r   = annual_rate / (12 * 100)          # monthly rate
        n   = years * 12                         # total instalments
        EMI = P * r * (1+r)^n / ((1+r)^n - 1)

    RAG-Policy Boundary Enforcement
    --------------------------------
    Before iterating, the function queries the canonical product-policy max
    tenure map (``_POLICY_MAX_TENURE``) for the requested ``loan_category``.
    If ``end_year`` exceeds the product cap:

    * ``policy_breached``  is set to ``True``.
    * ``policy_cap_years`` records the hard ceiling for this product.
    * ``redirect_product`` names the next-best compliant product (e.g. LAP).
    * The schedule is computed only for the compliant sub-range
      ``[start_year, min(end_year, policy_cap_years)]``.

    Per-Row DTI
    -----------
    When ``monthly_income > 0``, each row also carries a ``dti_pct`` field
    computed as ``(existing_monthly_emi + emi) / monthly_income * 100``.

    Parameters
    ----------
    principal : float
        Loan principal in Indian Rupees (> 0).
    annual_rate : float
        Annual interest rate as a percentage (e.g. 8.15 for 8.15% p.a.).
    start_year : int
        First tenure year to compute (>= 1).
    end_year : int
        Last tenure year to compute (inclusive).
    monthly_income : float, optional
        Gross monthly income for DTI computation (default 0 = skip DTI).
    existing_monthly_emi : float, optional
        Sum of existing monthly obligations for DTI computation.
    loan_category : str, optional
        Canonical product category name (e.g. "Personal Loan", "Home Loan").
        Used to enforce policy tenure caps from the RAG store.

    Returns
    -------
    dict with keys:
        schedule          : list[dict] -- one row per tenure year
        policy_breached   : bool  -- True when end_year > product cap
        policy_cap_years  : int   -- maximum allowed tenure for this category
        redirect_product  : str | None -- suggested compliant alternative
        breach_message    : str | None -- human-readable policy boundary notice
        principal         : float
        annual_rate       : float
        loan_category     : str
    """
    # Import single-source tenure caps from financial_service (no duplicate maps)
    from src.services.financial_service import CATEGORY_MAX_TENURES as _POLICY_MAX_TENURE
    _REDIRECT_ON_BREACH: Dict[str, str] = {
        "Personal Loan":  "Loan Against Property (up to 20 years) or Home Loan (up to 30 years)",
        "Business Loan":  "Loan Against Property (up to 20 years)",
        "Vehicle Loan":   "Personal Loan (up to 5 years) or Loan Against Property",
        "Gold Loan":      "Personal Loan (up to 5 years)",
        "Special / Micro-Loan": "Personal Loan or Business Loan",
    }

    category      = str(loan_category or "Personal Loan").strip()
    cap           = max_tenure_override if max_tenure_override is not None else _POLICY_MAX_TENURE.get(category, 30)
    policy_breached  = int(end_year) > cap
    effective_end    = min(int(end_year), cap)
    effective_start  = max(1, int(start_year))

    breach_message: Optional[str] = None
    redirect_product: Optional[str] = None
    if policy_breached:
        redirect_product = _REDIRECT_ON_BREACH.get(category)
        breach_message = (
            f"[POLICY BREACH] {category} maximum tenure is {cap} years (RAG-verified). "
            f"Tenures {cap + 1}-{end_year} years are NOT permitted under this product. "
            + (f"Consider: {redirect_product}." if redirect_product else "")
        )

    monthly_rate = annual_rate / (12.0 * 100.0)
    schedule = []

    for years in range(effective_start, effective_end + 1):
        months = years * 12

        if monthly_rate == 0.0:
            emi = round(principal / months, 2)
        else:
            factor = (1.0 + monthly_rate) ** months
            emi = round((principal * monthly_rate * factor) / (factor - 1.0), 2)

        total_payable  = round(emi * months, 2)
        total_interest = round(total_payable - principal, 2)

        row: Dict[str, Any] = {
            "tenure_years":   years,
            "total_months":   months,
            "interest_rate":  annual_rate,
            "monthly_emi":    emi,
            "total_interest": total_interest,
            "total_payable":  total_payable,
        }

        if monthly_income > 0:
            dti = round(((existing_monthly_emi + emi) / monthly_income) * 100.0, 1)
            row["dti_pct"] = dti

        schedule.append(row)

    return {
        "schedule":        schedule,
        "policy_breached": policy_breached,
        "policy_cap_years": cap,
        "redirect_product": redirect_product,
        "breach_message":  breach_message,
        "principal":       principal,
        "annual_rate":     annual_rate,
        "loan_category":   category,
    }


def calculate_max_loan_amount(monthly_income: float, existing_emi: float, annual_rate_percent: float, tenure_years: int, max_dti_pct: float = 55.0) -> float:
    """
    Calculates the maximum borrowing principal possible within a specified DTI limit.
    """
    if monthly_income <= 0 or tenure_years <= 0:
        return 0.0

    max_allowed_debt = monthly_income * (max_dti_pct / 100.0)
    available_monthly_emi = max_allowed_debt - float(existing_emi or 0.0)

    if available_monthly_emi <= 0:
        return 0.0

    r = (annual_rate_percent / 12.0) / 100.0
    n = int(tenure_years * 12)

    if r == 0:
        return round(available_monthly_emi * n, -3)

    principal = available_monthly_emi * (((1.0 + r) ** n) - 1.0) / (r * ((1.0 + r) ** n))
    return round(principal, -3)


def calculate_tenure_for_target_emi(
    principal: float,
    annual_rate_percent: float,
    target_emi: float,
    max_tenure_years: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Solves for the loan tenure (in months and years) that delivers a specific
    target monthly EMI using the standard reducing-balance formula.

    Feasibility Guard
    -----------------
    Verifies: target_emi > principal * monthly_rate
    If FALSE -> no finite tenure exists, returns feasible=False and reason_code.
    """
    import math as _math

    if principal <= 0 or target_emi <= 0:
        return {
            "feasible": False,
            "reason_code": "INVALID_INPUT",
            "principal": principal,
            "annual_rate_percent": annual_rate_percent,
            "monthly_rate_percent": (annual_rate_percent / 12.0) if annual_rate_percent else 0.0,
            "monthly_interest_floor": 0.0,
            "target_emi": target_emi,
            "reason": "Principal and target EMI must both be positive values.",
            "tenure_months": None,
            "tenure_years": None,
            "actual_emi": None,
        }

    r = (annual_rate_percent / 12.0) / 100.0
    monthly_interest = principal * r

    # Feasibility guard: target EMI must strictly exceed monthly accrued interest
    if annual_rate_percent > 0 and target_emi <= monthly_interest:
        return {
            "feasible": False,
            "reason_code": "TARGET_EMI_BELOW_MONTHLY_INTEREST",
            "principal": float(principal),
            "annual_rate_percent": float(annual_rate_percent),
            "monthly_rate_percent": round(annual_rate_percent / 12.0, 6),
            "monthly_interest_floor": round(monthly_interest, 2),
            "target_emi": float(target_emi),
            "max_tenure_years": max_tenure_years,
            "reason": (
                f"No finite repayment tenure exists because the target EMI of Rs.{target_emi:,.2f} "
                f"is at or below the monthly interest of Rs.{monthly_interest:,.2f} accruing "
                f"on the Rs.{principal:,.0f} principal at {annual_rate_percent}% p.a."
            ),
            # backward-compatible aliases
            "tenure_months": None,
            "tenure_years": None,
            "actual_emi": None,
        }

    # Solve for exact tenure in months
    if r == 0:
        exact_months = _math.ceil(principal / target_emi)
    else:
        ratio = 1.0 - (principal * r / target_emi)
        if ratio <= 0:
            return {
                "feasible": False,
                "reason_code": "TARGET_EMI_BELOW_MONTHLY_INTEREST",
                "principal": float(principal),
                "annual_rate_percent": float(annual_rate_percent),
                "monthly_rate_percent": round(annual_rate_percent / 12.0, 6),
                "monthly_interest_floor": round(monthly_interest, 2),
                "target_emi": float(target_emi),
                "max_tenure_years": max_tenure_years,
                "reason": "Cannot compute tenure: numerical underflow after feasibility check.",
                "tenure_months": None,
                "tenure_years": None,
                "actual_emi": None,
            }
        exact_months = int(_math.ceil(-_math.log(ratio) / _math.log(1.0 + r)))

    exact_years_decimal = round(exact_months / 12.0, 4)

    # Whole-year tenure -- banks issue in whole-year increments.
    # EMI is recomputed using whole_year_months, never with fractional years.
    whole_year   = int(_math.ceil(exact_months / 12.0))
    whole_months = whole_year * 12
    emi_whole    = calculate_emi(principal, annual_rate_percent, whole_year)

    exceeds_max = bool(max_tenure_years and whole_year > max_tenure_years)
    emi_at_max = calculate_emi(principal, annual_rate_percent, max_tenure_years) if (max_tenure_years and max_tenure_years > 0) else None

    reason_parts = [
        f"To achieve a monthly EMI <= Rs.{target_emi:,.2f} on a principal of ",
        f"Rs.{principal:,.0f} at {annual_rate_percent}% p.a., a minimum of ",
        f"{exact_months} months ({exact_years_decimal:.2f} years) is required. ",
        f"The nearest whole-year tenure is {whole_year} years ({whole_months} months), ",
        f"with an actual EMI of Rs.{emi_whole:,.2f}.",
    ]
    if exceeds_max:
        reason_parts.append(
            f" NOTE: {whole_year} years exceeds this product's maximum of "
            f"{max_tenure_years} years -- the target EMI cannot be achieved within product limits."
        )
    reason = "".join(reason_parts)

    return {
        "feasible":                   True,
        "reason_code":                "EXCEEDS_MAX_TENURE" if exceeds_max else "FEASIBLE",
        "principal":                  float(principal),
        "annual_rate_percent":        float(annual_rate_percent),
        "monthly_rate_percent":       round(annual_rate_percent / 12.0, 6),
        "monthly_interest_floor":     round(monthly_interest, 2),
        "target_emi":                 float(target_emi),
        "exact_tenure_months":        exact_months,
        "exact_tenure_years_decimal": exact_years_decimal,
        "whole_year_tenure":          whole_year,
        "whole_year_months":          whole_months,
        "emi_at_whole_year_tenure":   emi_whole,
        "max_tenure_years":           max_tenure_years,
        "max_tenure_months":          (max_tenure_years * 12) if max_tenure_years else None,
        "emi_at_max_tenure":          emi_at_max,
        "exceeds_product_max":        exceeds_max,
        "reason":                     reason,
        # backward-compatible aliases (callers using old keys still work)
        "tenure_months":              whole_months,
        "tenure_years":               whole_year,
        "actual_emi":                 emi_whole,
    }

def calculate_dti(monthly_income: float, existing_emi: float, new_emi: float) -> float:
    """
    Calculates Debt-to-Income (DTI) ratio percentage:
    ((existing_emi + new_emi) / monthly_income) * 100

    Returns:
        float: DTI percentage rounded to 1 decimal place. Sentinel 999.0 if income <= 0.
    """
    if monthly_income <= 0:
        return 999.0

    total_debt = float(existing_emi or 0.0) + float(new_emi or 0.0)
    dti = (total_debt / float(monthly_income)) * 100.0
    return round(dti, 1)


def check_eligibility(profile: Dict[str, Any], product: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates a customer profile against a single loan product's criteria in order:
    1. Category & Sub-Type alignment
    2. Minimum income requirement
    3. Minimum & Maximum loan amount
    4. Maximum tenure limits
    5. Product-specific DTI threshold
    6. Minimum credit score (if provided)

    Returns:
        dict: Detailed eligibility evaluation, financial metrics, and profit parameters.
    """
    reasons_failed: List[str] = []

    user_raw_purpose = profile.get("loan_purpose")
    norm_category = normalize_category(user_raw_purpose)
    prod_category = str(product.get("category") or "").strip()

    if prod_category.lower() != norm_category.lower():
        reasons_failed.append(
            f"Category mismatch: requested '{user_raw_purpose}' ({norm_category}), product is '{prod_category}'."
        )

    monthly_income = float(profile.get("monthly_income") or 0.0)
    min_income = float(product.get("min_income") or 0.0)
    if monthly_income < min_income:
        reasons_failed.append(
            f"Income of ₹{monthly_income:,.0f} is below minimum requirement of ₹{min_income:,.0f}."
        )

    requested_amount = float(profile.get("requested_amount") or 0.0)
    min_amount = float(product.get("min_amount") or 0.0)
    max_amount = float(product.get("max_amount") or 0.0)

    if requested_amount < min_amount and min_amount > 0:
        reasons_failed.append(
            f"Requested amount ₹{requested_amount:,.0f} is below minimum limit of ₹{min_amount:,.0f}."
        )
    if requested_amount > max_amount and max_amount > 0:
        reasons_failed.append(
            f"Requested amount ₹{requested_amount:,.0f} exceeds maximum product limit of ₹{max_amount:,.0f}."
        )

    tenure_years = int(profile.get("tenure_years") or 0)
    max_tenure = int(product.get("max_tenure_years") or 30)
    effective_tenure = min(tenure_years, max_tenure) if tenure_years > 0 else max_tenure

    if tenure_years > max_tenure:
        reasons_failed.append(
            f"Requested tenure of {tenure_years} years exceeds maximum of {max_tenure} years (capped to {max_tenure} years)."
        )

    interest_rate = float(product.get("interest_rate") or 0.0)
    emi = calculate_emi(requested_amount, interest_rate, effective_tenure)

    existing_emi = float(profile.get("existing_emi") or 0.0)
    dti = calculate_dti(monthly_income, existing_emi, emi)

    # Product-specific DTI threshold (e.g. 60% for Home/Education, 55% for Personal, 75% for Gold)
    max_dti_allowed = float(product.get("max_dti_limit") or (float(DTI_THRESHOLD) * 100.0))

    if dti > max_dti_allowed:
        reasons_failed.append(
            f"DTI ratio of {dti:.1f}% exceeds product maximum threshold of {max_dti_allowed:.0f}%."
        )

    # Credit Score check if provided
    user_cibil = profile.get("credit_score") or profile.get("cibil")
    min_cibil = int(product.get("min_credit_score") or 600)
    if user_cibil:
        try:
            cibil_val = int(user_cibil)
            if cibil_val < min_cibil:
                reasons_failed.append(
                    f"Credit score of {cibil_val} is below product requirement of {min_cibil}."
                )
        except (ValueError, TypeError):
            pass

    is_eligible = len(reasons_failed) == 0

    # Composite Ranking Score:
    # Score = (Eligibility * 50) + (Affordability Score) + (Bank Profit Margin * 5) + (Flexibility * 1.5)
    margin = float(product.get("bank_margin_percent") or 2.0)
    flexibility = int(product.get("flexibility_score") or 5)
    affordability_score = max(0.0, 100.0 - min(dti, 100.0)) * 0.25
    profit_score = margin * 5.0
    flex_score = flexibility * 1.5
    eligibility_weight = 50.0 if is_eligible else 0.0

    composite_score = round(eligibility_weight + affordability_score + profit_score + flex_score, 2)

    features = product.get("features_summary")
    if isinstance(features, str) and features.startswith("["):
        try:
            features = json.loads(features)
        except Exception:
            pass

    # ── Primary failure reason (first failed check, human-readable) ──────────
    primary_reason: str
    if is_eligible:
        primary_reason = "All eligibility criteria met."
    else:
        primary_reason = reasons_failed[0] if reasons_failed else "Eligibility criteria not met."

    return {
        # ── Core product identifiers ─────────────────────────────────────────
        "product_id":           product.get("product_id"),
        "product_name":         product.get("product_name"),
        "category":             product.get("category"),
        "sub_type":             product.get("sub_type") or product.get("sub_type_name") or product.get("category"),
        "sub_type_name":        product.get("sub_type_name") or product.get("sub_type"),
        "target_audience":      product.get("target_audience") or "General",
        "rate_type":            product.get("rate_type", "Fixed"),
        "bank_margin_percent":  margin,
        "flexibility_score":    flexibility,
        "composite_score":      composite_score,
        "min_income":           min_income,
        "min_amount":           min_amount,
        "max_amount":           max_amount,
        "max_tenure_years":     max_tenure,
        "processing_fee_pct":   float(product.get("processing_fee_pct") or 0.5),
        "min_credit_score":     min_cibil,
        "max_dti_limit":        max_dti_allowed,
        "moratorium_allowed":   bool(product.get("moratorium_allowed")),
        "moratorium_details":   product.get("moratorium_details", ""),
        "collateral_required":  bool(product.get("collateral_required")),
        "features_summary":     features or [],
        # ── Python-computed financial figures (source of truth) ───────────────
        "interest_rate":        interest_rate,
        "recommended_amount":   requested_amount,       # exact Python float, no rounding
        "recommended_tenure":   effective_tenure,        # years, capped to product max
        "emi":                  emi,                     # reducing-balance, 2dp
        "dti":                  dti,                     # (existing+new EMI)/income * 100, 1dp
        "effective_tenure":     effective_tenure,
        # ── Eligibility verdict ───────────────────────────────────────────────
        "eligible":             is_eligible,
        "eligibility_status":   "Qualified" if is_eligible else "Needs Adjustment",
        "reasons_failed":       reasons_failed,
        "reason":               primary_reason,          # single clean sentence for UI / prompt
    }


def rank_products(profile: Dict[str, Any], all_products: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
    """
    Ranks matching loan products using the Profit & Affordability Matrix and selects the Top 4.
    Prioritizes same-category products sorted by highest composite score.
    """
    evaluated = [check_eligibility(profile, p) for p in all_products]
    norm_category = normalize_category(profile.get("loan_purpose"))

    same_category = [
        p for p in evaluated if str(p.get("category") or "").strip().lower() == norm_category.lower()
    ]
    if not same_category:
        same_category = evaluated

    # Sort descending by composite score, then ascending by DTI and interest rate
    same_category.sort(
        key=lambda x: (x["composite_score"], -x["dti"], -x["interest_rate"]),
        reverse=True
    )

    if len(same_category) >= top_k:
        return same_category[:top_k]

    # If category has fewer than top_k, backfill from other categories
    remaining_needed = top_k - len(same_category)
    other_products = [p for p in evaluated if p not in same_category]
    other_products.sort(key=lambda x: x["composite_score"], reverse=True)
    return same_category + other_products[:remaining_needed]


def generate_counter_offer(profile: Dict[str, Any], product: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Counter-Offer Engine: generates structured alternative loan terms whenever the
    computed DTI exceeds the product's threshold (default 55%).

    Trigger condition
    -----------------
    DTI > threshold_percent  -->  always fires, regardless of product.eligible flag.
    This ensures the counter-offer engine activates even when check_eligibility() is
    called with an eligible product that has borderline DTI.

    Strategies (tried in priority order)
    -------------------------------------
    1. Tenure Extension    -- extend repayment up to product max_tenure in 2-5 year steps.
    2. Principal Reduction -- reduce amount in 10% increments until DTI qualifies.
    3. Cross-Category Alt  -- propose LAP (20yr) for Personal/Business loans >= Rs.5L.

    Returns
    -------
    dict | None
        Structured counter-offer with keys:
            type, product_name, new_tenure_years, new_amount, new_emi, new_dti,
            dti_threshold_pct, message
        Returns None when no viable alternative can be computed.
    """
    monthly_income  = float(profile.get("monthly_income")   or 0.0)
    existing_emi    = float(profile.get("existing_emi")     or 0.0)
    requested_amount = float(profile.get("requested_amount") or 0.0)
    current_tenure  = int(profile.get("tenure_years")        or 0)
    max_tenure      = int(product.get("max_tenure_years")    or 30)
    rate            = float(product.get("interest_rate")     or 0.0)
    threshold_percent = float(
        product.get("max_dti_limit") or (float(DTI_THRESHOLD) * 100.0)
    )

    # ── Explicit DTI threshold guard ─────────────────────────────────────────
    # Compute the current EMI + DTI with the requested parameters.
    # If DTI is within threshold the caller shouldn't need a counter-offer,
    # but we still honour the call in case the product is ineligible for other reasons.
    effective_tenure_now = current_tenure if current_tenure > 0 else max_tenure
    current_emi = calculate_emi(requested_amount, rate, effective_tenure_now)
    current_dti = calculate_dti(monthly_income, existing_emi, current_emi)

    if monthly_income <= 0 or requested_amount <= 0:
        return None

    # ── Strategy 1: Tenure Extension ─────────────────────────────────────────
    if current_tenure < max_tenure:
        step = 2 if max_tenure <= 7 else 5
        for candidate_tenure in range(current_tenure + step, max_tenure + 1, step):
            candidate_emi = calculate_emi(requested_amount, rate, candidate_tenure)
            candidate_dti = calculate_dti(monthly_income, existing_emi, candidate_emi)
            if candidate_dti <= threshold_percent:
                return {
                    "type":               "tenure_extension",
                    "product_name":       product.get("product_name"),
                    "new_tenure_years":   candidate_tenure,
                    "new_amount":         requested_amount,
                    "new_emi":            candidate_emi,
                    "new_dti":            candidate_dti,
                    "dti_threshold_pct": threshold_percent,
                    "message": (
                        f"Extending your repayment tenure to {candidate_tenure} years reduces your monthly EMI to "
                        f"Rs.{candidate_emi:,.2f} and lowers your DTI to {candidate_dti:.1f}% "
                        f"(within the {threshold_percent:.0f}% limit)."
                    ),
                }

    # ── Strategy 2: Principal Reduction ──────────────────────────────────────
    use_tenure = current_tenure if current_tenure > 0 else max_tenure
    for frac in [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4]:
        candidate_amount = round(requested_amount * frac, -3)
        candidate_emi    = calculate_emi(candidate_amount, rate, use_tenure)
        candidate_dti    = calculate_dti(monthly_income, existing_emi, candidate_emi)
        if candidate_dti <= threshold_percent:
            return {
                "type":               "amount_reduction",
                "product_name":       product.get("product_name"),
                "new_tenure_years":   use_tenure,
                "new_amount":         candidate_amount,
                "new_emi":            candidate_emi,
                "new_dti":            candidate_dti,
                "dti_threshold_pct": threshold_percent,
                "message": (
                    f"Adjusting your loan principal to Rs.{candidate_amount:,.0f} at {use_tenure} years "
                    f"reduces your monthly EMI to Rs.{candidate_emi:,.2f} with a qualifying DTI of {candidate_dti:.1f}%."
                ),
            }

    # ── Strategy 3: Cross-Category Alternative ────────────────────────────────
    category = product.get("category", "")
    if category in ["Personal Loan", "Business Loan"] and requested_amount >= 500_000.0:
        lap_products = db_handler.get_products_by_category("Loan Against Property")
        if lap_products:
            lap_prod   = lap_products[0]
            lap_rate   = float(lap_prod.get("interest_rate", 9.25))
            lap_tenure = 20
            lap_emi    = calculate_emi(requested_amount, lap_rate, lap_tenure)
            lap_dti    = calculate_dti(monthly_income, existing_emi, lap_emi)
            if lap_dti <= 60.0:
                return {
                    "type":               "cross_category_alternative",
                    "product_name":       lap_prod.get("product_name"),
                    "category":           "Loan Against Property",
                    "new_tenure_years":   lap_tenure,
                    "new_amount":         requested_amount,
                    "new_emi":            lap_emi,
                    "new_dti":            lap_dti,
                    "dti_threshold_pct": 60.0,
                    "message": (
                        f"Pledging residential or commercial property under '{lap_prod.get('product_name')}' "
                        f"unlocks a 20-year tenure at {lap_rate}% p.a., bringing your monthly EMI down to "
                        f"Rs.{lap_emi:,.2f} with an eligible DTI of {lap_dti:.1f}%."
                    ),
                }

    return None


def generate_negotiation_packages(profile: Dict[str, Any], rejection_reason: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Persistent Re-Offering Engine ("Offer-on-Offer"):
    Generates 3 structured pre-approved negotiation packages when a user hesitates or rejects an initial offer.
    """
    income = float(profile.get("monthly_income") or 0.0)
    existing_emi = float(profile.get("existing_emi") or 0.0)
    req_amount = float(profile.get("requested_amount") or 0.0)
    current_tenure = int(profile.get("tenure_years") or 0)
    category = normalize_category(profile.get("loan_purpose"))

    all_cat_products = db_handler.get_products_by_category(str(category))
    if not all_cat_products:
        all_cat_products = db_handler.get_all_loan_products()

    packages: List[Dict[str, Any]] = []

    # Package 1: Lowest Monthly EMI (Max Tenure Extension)
    max_tenure_prod = max(all_cat_products, key=lambda p: p.get("max_tenure_years", 0))
    target_tenure = int(max_tenure_prod.get("max_tenure_years") or 30)
    if target_tenure > current_tenure:
        ext_rate = float(max_tenure_prod.get("interest_rate") or 9.0)
        ext_emi = calculate_emi(req_amount, ext_rate, target_tenure)
        ext_dti = calculate_dti(income, existing_emi, ext_emi)
        packages.append({
            "package_id": "PKG-LOWEST-EMI",
            "title": "📉 Lowest Monthly EMI Plan",
            "strategy": "Tenure Extension",
            "product_name": max_tenure_prod.get("product_name"),
            "interest_rate": ext_rate,
            "tenure_years": target_tenure,
            "amount": req_amount,
            "emi": ext_emi,
            "dti": ext_dti,
            "description": f"Extended to {target_tenure} years under {max_tenure_prod.get('product_name')} to drop your monthly payment to ₹{ext_emi:,.2f}/mo (DTI: {ext_dti:.1f}%)."
        })

    # Package 2: Lowest Interest Rate (Prime Concession Variant)
    lowest_rate_prod = min(all_cat_products, key=lambda p: p.get("interest_rate", 99.0))
    low_rate = float(lowest_rate_prod.get("interest_rate"))
    low_tenure = min(current_tenure or 20, int(lowest_rate_prod.get("max_tenure_years") or 20))
    low_emi = calculate_emi(req_amount, low_rate, low_tenure)
    low_dti = calculate_dti(income, existing_emi, low_emi)
    packages.append({
        "package_id": "PKG-PRIME-RATE",
        "title": "⭐ Prime Base Rate Concession",
        "strategy": "Special Variant",
        "product_name": lowest_rate_prod.get("product_name"),
        "interest_rate": low_rate,
        "tenure_years": low_tenure,
        "amount": req_amount,
        "emi": low_emi,
        "dti": low_dti,
        "description": f"Concessional {low_rate}% p.a. rate under {lowest_rate_prod.get('product_name')} ({lowest_rate_prod.get('sub_type', 'Prime')}) with monthly EMI of ₹{low_emi:,.2f}/mo."
    })

    # Package 3: Optimized Principal (Balanced Affordability Sweetspot)
    target_dti_capacity = (income * 0.40) - existing_emi if income > 0 else 0.0
    if target_dti_capacity > 0:
        opt_tenure = current_tenure if current_tenure > 0 else 20
        opt_prod = all_cat_products[0]
        opt_rate = float(opt_prod.get("interest_rate") or 9.0)
        opt_amount = calculate_max_loan_amount(income * 0.75, existing_emi, opt_rate, opt_tenure, max_dti_pct=50.0)
        if opt_amount > 0 and opt_amount < req_amount:
            opt_emi = calculate_emi(opt_amount, opt_rate, opt_tenure)
            opt_dti = calculate_dti(income, existing_emi, opt_emi)
            packages.append({
                "package_id": "PKG-BALANCED-BUDGET",
                "title": "⚖️ Balanced Budget Optimization",
                "strategy": "Principal Right-Sizing",
                "product_name": opt_prod.get("product_name"),
                "interest_rate": opt_rate,
                "tenure_years": opt_tenure,
                "amount": opt_amount,
                "emi": opt_emi,
                "dti": opt_dti,
                "description": f"Right-sized principal of ₹{opt_amount:,.0f} to maintain a comfortable {opt_dti:.1f}% DTI with EMI of ₹{opt_emi:,.2f}/mo."
            })

    return packages


def detect_negotiation_intent(message: str) -> Optional[str]:
    """
    Detects customer negotiation triggers or price sensitivity in user messages.
    """
    lowered = message.lower()
    if re.search(r'(expensive|high emi|lower emi|too high|reduce rate|discount|cannot afford|cant afford|reject|not interested|think about it|reduce amount|negotiate|better offer|lower rate)', lowered):
        return "price_sensitivity"
    if re.search(r'(extend tenure|more years|longer tenure|increase tenure|change tenure|longer term)', lowered):
        return "tenure_request"
    if re.search(r'(higher amount|more loan|increase amount|can i get more|higher loan|more amount|increase principal)', lowered):
        return "higher_amount_request"
    return None


def get_negotiation_facts_for_prompt(profile: Dict[str, Any]) -> str:
    """
    Computes deterministic negotiation and concession scenarios for injection into the agent's prompt.
    Provides precise numbers so the AI advisor can negotiate persuasively with zero math hallucinations.
    """
    income = float(profile.get("monthly_income") or 0.0)
    existing_emi = float(profile.get("existing_emi") or 0.0)
    req_amount = float(profile.get("requested_amount") or 0.0)
    tenure = int(profile.get("tenure_years") or 0)
    category = normalize_category(profile.get("loan_purpose"))

    if not profile.get("loan_purpose") or income <= 0:
        return "Standard policy options apply."

    products = db_handler.get_products_by_category(str(category))
    if not products:
        products = db_handler.get_all_loan_products()

    product = products[0] if products else {}
    rate = float(product.get("interest_rate") or 9.0)
    max_tenure = int(product.get("max_tenure_years") or 30)

    facts = []

    if req_amount > 0 and tenure > 0:
        base_emi = calculate_emi(req_amount, rate, tenure)
        base_dti = calculate_dti(income, existing_emi, base_emi)
        facts.append(f"- Current Base Scenario: Principal ₹{req_amount:,.0f} over {tenure} yrs @ {rate}% = EMI ₹{base_emi:,.2f} (DTI: {base_dti:.1f}%)")

        # Scenario 1: Extended Tenure Option (Lower Monthly EMI)
        if tenure < max_tenure:
            ext_tenure = min(max_tenure, tenure + (5 if tenure <= 20 else 2))
            ext_emi = calculate_emi(req_amount, rate, ext_tenure)
            ext_dti = calculate_dti(income, existing_emi, ext_emi)
            savings = base_emi - ext_emi
            facts.append(
                f"- Negotiation Lever A (Lower EMI via Tenure Extension): Extending tenure to {ext_tenure} years reduces monthly EMI to ₹{ext_emi:,.2f} (saves ₹{savings:,.2f}/mo, DTI {ext_dti:.1f}%)."
            )

        # Scenario 2: Maximum Eligible Loan Capacity
        max_principal = calculate_max_loan_amount(income, existing_emi, rate, max_tenure)
        if max_principal > 0:
            facts.append(
                f"- Negotiation Lever B (Maximum Borrowing Power): At customer's income and maximum {max_tenure}-year tenure, the highest qualifying loan amount is ₹{max_principal:,.0f}."
            )

    packages = generate_negotiation_packages(profile)
    if packages:
        facts.append("- Pre-Computed Persistent Re-Offer Packages:")
        for pkg in packages:
            facts.append(f"  * [{pkg['title']}]: {pkg['description']}")

    facts.append(
        "- Policy Value-Adds: Zero prepayment penalty on floating rate loans; Relationship Manager can evaluate relationship interest discounts up to 0.25%."
    )

    return "\n".join(facts)


def generate_explanation(profile: Dict[str, Any], ranked_product: Dict[str, Any]) -> str:
    """
    Generates a 1-2 sentence customer-friendly explanation for a loan recommendation.
    Uses strictly pre-computed numbers in the prompt; LLM performs no arithmetic.
    """
    p_name = ranked_product.get("product_name", "Loan Product")
    category = ranked_product.get("category", "")
    sub_type = ranked_product.get("sub_type", "")
    rate = ranked_product.get("interest_rate", 0.0)
    emi = ranked_product.get("emi", 0.0)
    dti = ranked_product.get("dti", 0.0)
    status = ranked_product.get("eligibility_status", "Qualified")
    income = float(profile.get("monthly_income") or 0.0)
    amount = float(profile.get("requested_amount") or 0.0)
    tenure = int(ranked_product.get("effective_tenure") or profile.get("tenure_years") or 0)
    mora = ranked_product.get("moratorium_details")

    prompt_text = (
        "You are a helpful loan advisor for an Indian bank. "
        "Write 1-2 customer-friendly sentences explaining why this loan product variant matches the customer.\n\n"
        "CRITICAL RULES:\n"
        "1. Do NOT perform any calculations yourself. Only explain using the exact facts below.\n"
        "2. State the product name, interest rate, EMI, and why the DTI fits their income.\n\n"
        "FACTS:\n"
        f"- Product: {p_name} ({category} - {sub_type})\n"
        f"- Requested Amount: ₹{amount:,.0f}\n"
        f"- Tenure: {tenure} years\n"
        f"- Interest Rate: {rate}% p.a.\n"
        f"- Monthly EMI: ₹{emi:,.2f}\n"
        f"- Monthly Income: ₹{income:,.2f}\n"
        f"- Total DTI: {dti}%\n"
        f"- Eligibility Status: {status}\n"
        f"- Moratorium: {mora or 'None'}"
    )

    messages = [
        {"role": "system", "content": "You are a professional banking loan advisor."},
        {"role": "user", "content": prompt_text},
    ]

    try:
        explanation = get_completion(messages, temperature=0.3, max_tokens=200)
        return explanation.strip()
    except LLMClientError:
        if ranked_product.get("eligible"):
            return (
                f"The {p_name} ({sub_type}) is an ideal fit, offering a competitive {rate}% interest rate with an estimated "
                f"monthly EMI of ₹{emi:,.2f}. Based on your monthly income of ₹{income:,.2f}, your resulting DTI is "
                f"{dti}%, which meets our healthy affordability threshold."
            )
        else:
            return (
                f"The {p_name} offers a {rate}% interest rate with a monthly EMI of ₹{emi:,.2f}. "
                f"However, your current total DTI is {dti}%, which exceeds our {float(DTI_THRESHOLD)*100:.0f}% guideline."
            )


def get_recommendation(profile: Dict[str, Any], top_k: int = 4) -> Dict[str, Any]:
    """
    Main orchestrator for generating loan recommendations.
    Fetches catalog products, ranks Top 4 options using the Composite Profit & Affordability Matrix,
    generates natural explanations, and constructs persistent negotiation packages.

    Counter-Offer Trigger
    ---------------------
    A counter-offer is generated when EITHER condition is true:
      * The top-ranked product is not eligible (reasons_failed is non-empty), OR
      * The top-ranked product DTI exceeds the product's max_dti_limit (default 55%).
    This guarantees the counter-offer engine always fires on high-DTI scenarios, even
    when the product is technically "Qualified" on all other criteria.

    Returns
    -------
    dict:
        recommendations      : list of up to top_k ranked products
        counter_offer        : structured alternative terms dict, or None
        negotiation_packages : list of pre-computed offer-on-offer packages
        lead_score           : 'Hot' | 'Warm' | 'Cold'
    """
    db_handler.init_db()
    all_products = db_handler.get_all_loan_products()

    # Seed products catalog from JSON if database is empty
    if not all_products or len(all_products) < 80:
        db_handler.seed_catalog_from_json(force_reseed=False)
        all_products = db_handler.get_all_loan_products()

    ranked = rank_products(profile, all_products, top_k=top_k)

    for prod in ranked:
        prod["explanation"] = generate_explanation(profile, prod)

    # ── Counter-offer trigger: ineligible OR DTI exceeds product threshold ────
    counter_offer = None
    if ranked:
        top = ranked[0]
        top_dti           = float(top.get("dti", 0.0))
        top_dti_threshold = float(top.get("max_dti_limit") or (float(DTI_THRESHOLD) * 100.0))
        dti_breached      = top_dti > top_dti_threshold
        if not top["eligible"] or dti_breached:
            counter_offer = generate_counter_offer(profile, top)

    negotiation_packages = generate_negotiation_packages(profile)
    lead_score = calculate_lead_score(profile, {"recommendations": ranked, "counter_offer": counter_offer})

    return {
        "recommendations":      ranked,
        "counter_offer":        counter_offer,
        "negotiation_packages": negotiation_packages,
        "lead_score":           lead_score,
    }


def get_structured_recommendation(profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns a **clean, JSON-serializable** recommendation summary shaped for
    direct injection into ``customer_context["financials"]`` and sidebar rendering.

    This is the single source of truth for all financial numbers surfaced to
    the conversation agent and the UI.  The LLM receives these exact figures
    and is prohibited from recalculating them.

    Keys
    ----
    top_product_name     : str   -- human-readable product name
    top_product_id       : str   -- DB product ID
    recommended_amount   : float -- exact requested principal (Rs.)
    recommended_tenure   : int   -- effective tenure in years
    interest_rate_pct    : float -- annual interest rate
    emi                  : float -- reducing-balance EMI, 2 dp
    dti_pct              : float -- total DTI percentage, 1 dp
    dti_threshold_pct    : float -- product's max allowed DTI
    dti_breached         : bool  -- True when DTI > threshold
    eligible             : bool  -- overall eligibility verdict
    eligibility_status   : str   -- "Qualified" | "Needs Adjustment"
    reason               : str   -- primary human-readable verdict sentence
    lead_score           : str   -- "Hot" | "Warm" | "Cold"
    counter_offer        : dict | None -- structured alternative terms (or None)
    negotiation_packages : list  -- pre-computed offer-on-offer packages
    all_recommendations  : list  -- full ranked list (up to 4 products)
    formula_validated    : bool  -- result of EMI formula self-test

    Returns an empty skeleton dict (all numeric keys = None) when the profile
    lacks sufficient data to compute recommendations.
    """
    # Skeleton returned when data is insufficient
    _empty: Dict[str, Any] = {
        "top_product_name":     None,
        "top_product_id":       None,
        "recommended_amount":   None,
        "recommended_tenure":   None,
        "interest_rate_pct":    None,
        "emi":                  None,
        "dti_pct":              None,
        "dti_threshold_pct":    None,
        "dti_breached":         False,
        "eligible":             None,
        "eligibility_status":   None,
        "reason":               "Insufficient profile data to compute recommendation.",
        "lead_score":           "Cold",
        "counter_offer":        None,
        "negotiation_packages": [],
        "all_recommendations":  [],
        "formula_validated":    False,
    }

    # Guard: need at minimum income + amount + tenure
    income  = float(profile.get("monthly_income")   or 0.0)
    amount  = float(profile.get("requested_amount") or 0.0)
    tenure  = int(profile.get("tenure_years")       or 0)
    if income <= 0 or amount <= 0 or tenure <= 0:
        return _empty

    # Run EMI formula self-test (once per call, cheap)
    formula_check = validate_emi_formula()

    try:
        result = get_recommendation(profile, top_k=4)
    except Exception as err:
        logger.error("get_structured_recommendation: get_recommendation failed: %s", err)
        _empty["reason"] = f"Recommendation engine error: {err}"
        return _empty

    ranked = result.get("recommendations", [])
    if not ranked:
        _empty["reason"] = "No matching loan products found for the given profile."
        return _empty

    top               = ranked[0]
    top_dti           = float(top.get("dti", 0.0))
    top_dti_threshold = float(top.get("max_dti_limit") or (float(DTI_THRESHOLD) * 100.0))

    return {
        # ── Top product snapshot ──────────────────────────────────────────────
        "top_product_name":     top.get("product_name"),
        "top_product_id":       top.get("product_id"),
        # ── Python-computed financials (source of truth) ──────────────────────
        "recommended_amount":   top.get("recommended_amount", amount),
        "recommended_tenure":   top.get("recommended_tenure", tenure),
        "interest_rate_pct":    top.get("interest_rate"),
        "emi":                  top.get("emi"),
        "dti_pct":              top_dti,
        "dti_threshold_pct":    top_dti_threshold,
        "dti_breached":         top_dti > top_dti_threshold,
        # ── Eligibility verdict ───────────────────────────────────────────────
        "eligible":             top.get("eligible"),
        "eligibility_status":   top.get("eligibility_status"),
        "reason":               top.get("reason", ""),
        # ── Lead & negotiation ────────────────────────────────────────────────
        "lead_score":           result.get("lead_score", "Cold"),
        "counter_offer":        result.get("counter_offer"),
        "negotiation_packages": result.get("negotiation_packages", []),
        # ── Full ranked list (for UI card rendering) ──────────────────────────
        "all_recommendations":  ranked,
        # ── Formula integrity ─────────────────────────────────────────────────
        "formula_validated":    formula_check["passed"],
    }



