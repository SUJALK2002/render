"""
Financial Service Module for LoanLead AI.
==========================================

Single source of truth for:
  * CATEGORY_BASE_RATES    -- indicative floor rates by loan category
  * CATEGORY_MAX_TENURES   -- maximum repayment periods by loan category
  * resolve_rate_and_tenure()  -- priority: selected_product > DB min > category floor
  * validate_calculation_inputs() -- guards against silent defaults
  * Deterministic renderer functions (format Python values; no math)

Design contract
---------------
* This module NEVER calls the LLM.
* Renderer functions ONLY format pre-computed Python values into strings.
* They do NOT perform any arithmetic themselves.
* All financial math stays in recommendation.py.
"""

from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. SINGLE-SOURCE RATE AND TENURE TABLES
# ==============================================================================

CATEGORY_BASE_RATES: Dict[str, float] = {
    "Home Loan":             8.15,
    "Education Loan":        8.45,
    "Vehicle Loan":          8.65,
    "Business Loan":         9.25,
    "Personal Loan":         10.25,
    "Gold Loan":             7.50,
    "Loan Against Property": 9.00,
    "Special / Micro-Loan":  10.00,
}

CATEGORY_MAX_TENURES: Dict[str, int] = {
    "Home Loan":             30,
    "Education Loan":        20,
    "Vehicle Loan":          7,
    "Personal Loan":         5,
    "Business Loan":         10,
    "Gold Loan":             4,
    "Loan Against Property": 20,
    "Special / Micro-Loan":  7,
}

CATEGORY_DTI_CAPS: Dict[str, float] = {
    "Home Loan":             60.0,
    "Education Loan":        60.0,
    "Vehicle Loan":          55.0,
    "Business Loan":         55.0,
    "Personal Loan":         55.0,
    "Gold Loan":             75.0,
    "Loan Against Property": 60.0,
    "Special / Micro-Loan":  50.0,
}


# ==============================================================================
# 2. RATE AND TENURE RESOLUTION
# ==============================================================================

def resolve_rate_and_tenure(
    profile: Dict[str, Any],
    selected_product: Optional[Dict[str, Any]] = None,
    db_handler=None,
) -> Dict[str, Any]:
    from src.ai_engine.recommendation import normalize_category
    category = normalize_category(profile.get("loan_purpose"))

    if selected_product and selected_product.get("interest_rate"):
        rate = float(selected_product["interest_rate"])
        max_t = int(selected_product.get("max_tenure_years") or CATEGORY_MAX_TENURES.get(category, 30))
        dti_cap = float(selected_product.get("max_dti_limit") or CATEGORY_DTI_CAPS.get(category, 55.0))
        return {
            "rate": rate, "max_tenure": max_t, "dti_cap": dti_cap,
            "source": "product",
            "source_label": f"{selected_product.get('product_name','Product')} @ {rate}% p.a.",
            "product_id": selected_product.get("product_id"),
            "product_name": selected_product.get("product_name"),
            "is_indicative": False,
        }

    if db_handler is not None and category:
        try:
            products = db_handler.get_products_by_category(category)
            if products:
                best = min(products, key=lambda p: float(p.get("interest_rate") or 999.0))
                rate = float(best["interest_rate"])
                max_t = int(best.get("max_tenure_years") or CATEGORY_MAX_TENURES.get(category, 30))
                dti_cap = float(best.get("max_dti_limit") or CATEGORY_DTI_CAPS.get(category, 55.0))
                return {
                    "rate": rate, "max_tenure": max_t, "dti_cap": dti_cap,
                    "source": "db_best",
                    "source_label": f"Best indicative {category} rate: {rate}% p.a. (final rate set on product selection)",
                    "product_id": best.get("product_id"),
                    "product_name": best.get("product_name"),
                    "is_indicative": True,
                }
        except Exception as db_err:
            logger.warning("DB rate lookup failed (%s), falling back to category floor", db_err)

    rate  = CATEGORY_BASE_RATES.get(category, 10.25)
    max_t = CATEGORY_MAX_TENURES.get(category, 5)
    dti_cap = CATEGORY_DTI_CAPS.get(category, 55.0)
    return {
        "rate": rate, "max_tenure": max_t, "dti_cap": dti_cap,
        "source": "category_floor",
        "source_label": f"Indicative {category} rate: {rate}% p.a. (category floor)",
        "product_id": None, "product_name": None,
        "is_indicative": True,
    }


# ==============================================================================
# 3. INPUT VALIDATION
# ==============================================================================

def validate_calculation_inputs(
    principal: Optional[float],
    rate: Optional[float],
    tenure_years: Optional[int] = None,
    monthly_income: Optional[float] = None,
    require_income: bool = False,
) -> Dict[str, Any]:
    missing: List[str] = []
    errors:  List[str] = []

    if principal is None or principal <= 0:
        missing.append("requested_amount")
        errors.append("Loan amount must be provided and greater than zero.")

    if rate is None or rate <= 0:
        missing.append("interest_rate")
        errors.append("Interest rate could not be determined. Please select a loan product first.")

    if tenure_years is not None:
        if not isinstance(tenure_years, (int, float)) or int(tenure_years) <= 0:
            missing.append("tenure_years")
            errors.append("Repayment tenure must be at least 1 year.")

    if require_income:
        if monthly_income is None or monthly_income <= 0:
            missing.append("monthly_income")
            errors.append("Monthly income is required to compute the DTI ratio.")

    return {"valid": len(missing) == 0, "missing": missing, "errors": errors}


# ==============================================================================
# 4. DETERMINISTIC RENDERERS  (format only, zero arithmetic)
# ==============================================================================

def render_missing_inputs(missing_fields: List[str], errors: Optional[List[str]] = None) -> str:
    field_labels = {
        "requested_amount": "loan amount",
        "interest_rate":    "interest rate (select a product first)",
        "tenure_years":     "repayment tenure",
        "monthly_income":   "monthly income",
        "existing_emi":     "existing monthly EMI",
    }
    friendly = [field_labels.get(f, f.replace("_", " ")) for f in missing_fields]
    lines = ["I need a few more details before I can compute this for you:"]
    for f in friendly:
        lines.append(f"  - {f.title()}")
    if errors:
        lines.append("")
        lines.extend(errors)
    return "\n".join(lines)


def render_emi_result(
    principal: float,
    annual_rate: float,
    tenure_years: int,
    emi: float,
    dti_pct: Optional[float],
    income: Optional[float],
    source_label: str,
    is_indicative: bool = False,
) -> str:
    indicative_note = " *(indicative)*" if is_indicative else ""
    lines = [f"**EMI Calculation - {source_label}{indicative_note}**", ""]
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Loan Amount | Rs.{principal:,.2f} |")
    lines.append(f"| Interest Rate | {annual_rate:.2f}% p.a. |")
    lines.append(f"| Tenure | {tenure_years} year(s) ({tenure_years * 12} months) |")
    lines.append(f"| **Monthly EMI** | **Rs.{emi:,.2f}** |")
    if dti_pct is not None and income and income > 0:
        lines.append(f"| DTI Ratio | {dti_pct:.1f}% |")
    if is_indicative:
        lines.append("")
        lines.append(f"> {source_label}")
    return "\n".join(lines)


def render_emi_schedule(
    schedule_result: Dict[str, Any],
    source_label: str,
    is_indicative: bool = False,
) -> str:
    rows = schedule_result.get("schedule", [])
    principal = schedule_result.get("principal", 0.0)
    rate = schedule_result.get("annual_rate", 0.0)
    category = schedule_result.get("loan_category", "")
    policy_cap = schedule_result.get("policy_cap_years")
    breach = schedule_result.get("policy_breached", False)
    breach_msg = schedule_result.get("breach_message", "")

    indicative_note = " *(indicative)*" if is_indicative else ""
    lines = [f"**EMI Schedule - {source_label}{indicative_note}**", ""]
    lines.append(f"Principal: Rs.{principal:,.2f} | Rate: {rate:.2f}% p.a. | Category: {category}")

    if breach:
        lines.append("")
        lines.append(f"> **Policy Boundary**: {breach_msg}")
        if policy_cap:
            lines.append(f"> Only tenures 1-{policy_cap} years are shown (compliant range for {category}).")

    if not rows:
        lines.append("")
        lines.append("> No compliant tenures available in the requested range.")
        return "\n".join(lines)

    has_dti = "dti_pct" in rows[0]
    lines.append("")
    if has_dti:
        lines.append("| Tenure (yr) | Months | Monthly EMI | Total Interest | Total Payable | DTI% |")
        lines.append("|---|---|---|---|---|---|")
        for r in rows:
            lines.append(f"| {r['tenure_years']} | {r['total_months']} | Rs.{r['monthly_emi']:,.2f} | Rs.{r['total_interest']:,.2f} | Rs.{r['total_payable']:,.2f} | {r['dti_pct']:.1f}% |")
    else:
        lines.append("| Tenure (yr) | Months | Monthly EMI | Total Interest | Total Payable |")
        lines.append("|---|---|---|---|---|")
        for r in rows:
            lines.append(f"| {r['tenure_years']} | {r['total_months']} | Rs.{r['monthly_emi']:,.2f} | Rs.{r['total_interest']:,.2f} | Rs.{r['total_payable']:,.2f} |")

    if is_indicative:
        lines.append("")
        lines.append(f"> {source_label}")
    return "\n".join(lines)


def render_tenure_breach_with_alternatives(
    category: str, requested_start: int, requested_end: int,
    policy_cap: int, schedule_result: Optional[Dict[str, Any]],
    source_label: str, is_indicative: bool = False,
) -> str:
    lines = [f"**EMI Schedule - {category} (Policy-Compliant Range)**", ""]
    lines.append(
        f"> **Policy Limit**: {category} has a maximum tenure of **{policy_cap} years**. "
        f"Your request of {requested_start}-{requested_end} years exceeds this limit."
    )
    compliant_rows = schedule_result.get("schedule", []) if schedule_result else []
    if compliant_rows:
        lines.append(f"\n**Compliant EMI options for {category} (1-{policy_cap} years):**")
        lines.append(render_emi_schedule(schedule_result, source_label, is_indicative))
    else:
        lines.append("\n> No tenures within the compliant range were requested.")

    _ALTERNATIVES = {
        "Personal Loan":  [("Loan Against Property", "up to 20 years - requires property as collateral"),
                           ("Home Loan", "up to 30 years - requires housing/property purchase purpose")],
        "Business Loan":  [("Loan Against Property", "up to 20 years - requires property as collateral")],
        "Vehicle Loan":   [("Loan Against Property", "up to 20 years - requires property as collateral"),
                           ("Personal Loan", "up to 5 years - unsecured")],
        "Gold Loan":      [("Personal Loan", "up to 5 years - unsecured")],
        "Special / Micro-Loan": [("Personal Loan", "up to 5 years"), ("Business Loan", "up to 10 years")],
    }
    alts = _ALTERNATIVES.get(category, [])
    if alts:
        lines.append("\n**Alternatives for longer repayment (each requires separate eligibility verification):**")
        for prod, note in alts:
            lines.append(f"  - **{prod}** - {note}")
        lines.append("\n> To explore these, let me know your loan purpose and I will start a fresh eligibility check.")
    return "\n".join(lines)


# ==============================================================================
# 3b. DETERMINISTIC MONETARY PARSING HELPERS
# ==============================================================================
import re as _re

def _normalize_indian_amount(raw: str) -> Optional[float]:
    """Converts '15k', '1.5 lakh', '15,000', '20L', '1.5Cr' to a float. Returns None on failure."""
    if not raw:
        return None
    cleaned = raw.strip().lower().replace(",", "").replace("₹", "").replace("rs.", "").replace("rs", "").strip()
    m = _re.match(r"^([\d\.]+)\s*(k|lakh|l|lac|lacs|cr|crore)?$", cleaned, _re.I)
    if not m:
        return None
    val = float(m.group(1))
    suffix = (m.group(2) or "").lower()
    if suffix == "k":
        val *= 1_000.0
    elif suffix in ("lakh", "l", "lac", "lacs"):
        val *= 100_000.0
    elif suffix in ("cr", "crore"):
        val *= 10_000_000.0
    return val


def parse_target_emi(text: str) -> Optional[float]:
    """
    Extracts target monthly EMI from natural language messages.
    Handles '₹2,000 EMI', '2k EMI', 'EMI of 15,000', 'budget is 15k', 'afford 1.5 lakh/month', etc.
    Avoids capturing tenure numbers (e.g. 'EMI for 5 years').
    """
    if not text:
        return None
    # Pattern 1: amount BEFORE 'emi' (e.g. '₹2,000 EMI', '2000 emi', '2k emi', '2.5k monthly emi')
    m1 = _re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*(?:\s*(?:k|lakh|l|lac|lacs))?)\s*(?:monthly\s*)?emi\b", text, _re.I)
    if m1:
        v = _normalize_indian_amount(m1.group(1))
        if v and v > 0:
            return v
    # Pattern 2: 'emi' keyword followed by filler words then amount, NOT followed by tenure units
    m2 = _re.search(r"\b(?:emi|monthly\s*installment|monthly\s*payment|target\s*emi)[^0-9₹\n]*?(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*(?:\s*(?:k|lakh|l|lac|lacs))?)(?!\s*(?:years?|yrs?|yr|months?|mo|days?)\b)\b", text, _re.I)
    if m2:
        v = _normalize_indian_amount(m2.group(1))
        if v and v > 0:
            return v
    # Pattern 3: budget / afford keywords
    m3 = _re.search(r"\b(?:afford|budget|keep\s*(?:my\s*)?emi)[^0-9₹\n]*?(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*(?:\s*(?:k|lakh|l|lac|lacs))?)(?!\s*(?:years?|yrs?|yr|months?|mo|days?)\b)\b", text, _re.I)
    if m3:
        v = _normalize_indian_amount(m3.group(1))
        if v and v > 0:
            return v
    return None


def parse_loan_amount(text: str) -> Optional[float]:
    """
    Extracts requested loan amount / principal from natural language messages.
    Handles '₹20 lakh loan', '20L loan', '₹20,00,000 loan', 'for a 20 lakh loan', 'loan of 500000', etc.
    """
    if not text:
        return None
    # Pattern 1: amount before loan/principal (e.g. '20 lakh loan', '₹20L loan', '₹20,00,000 loan', '500000 principal')
    m1 = _re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*(?:\s*(?:k|lakh|l|lac|lacs|cr|crore))?)\s*(?:loan|principal|borrowing)\b", text, _re.I)
    if m1:
        v = _normalize_indian_amount(m1.group(1))
        if v and v >= 1000:
            return v
    # Pattern 2: 'for [a] [amount]' or 'on [a] [amount]' when 'lakh'/'crore'/'L' is specified (e.g. 'for 20 lakh', 'on 20L')
    m2 = _re.search(r"\b(?:for|on|of)\s+(?:a\s+)?(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*\s*(?:lakh|l|lac|lacs|cr|crore))\b", text, _re.I)
    if m2:
        v = _normalize_indian_amount(m2.group(1))
        if v and v >= 1000:
            return v
    # Pattern 3: loan keywords before amount (e.g. 'loan of 20 lakh', 'borrow 20L', 'need 500000', 'looking for 10 lakh')
    m3 = _re.search(r"\b(?:loan\s*(?:of|for|amount|amount\s*of|sum\s*of|worth)?|principal\s*(?:of)?|borrow|need|require|looking\s*for)[^0-9₹\n]*?(?:₹|rs\.?|inr)?\s*(\d[\d,\.]*(?:\s*(?:k|lakh|l|lac|lacs|cr|crore))?)\b", text, _re.I)
    if m3:
        v = _normalize_indian_amount(m3.group(1))
        if v and v >= 1000:
            return v
    return None


def format_rupees(amount: float) -> str:
    """Formats float as Indian currency string, e.g. 2000000.0 -> ₹20,00,000.00"""
    try:
        val = float(amount)
        is_neg = val < 0
        val = abs(val)
        parts = f"{val:.2f}".split(".")
        int_part = parts[0]
        dec_part = parts[1]
        if len(int_part) <= 3:
            res = int_part
        else:
            last3 = int_part[-3:]
            rest = int_part[:-3]
            chunks = []
            while len(rest) > 2:
                chunks.insert(0, rest[-2:])
                rest = rest[:-2]
            if rest:
                chunks.insert(0, rest)
            res = ",".join(chunks) + "," + last3
        return f"{'-' if is_neg else ''}₹{res}.{dec_part}"
    except Exception:
        return f"₹{amount:,.2f}"


def render_target_emi_tenure(
    result: Dict[str, Any],
    principal: float,
    target_emi: float,
    annual_rate: float,
    source_label: str,
    is_indicative: bool = False,
    max_product_tenure: Optional[int] = None,
) -> str:
    """
    Renders the target-EMI -> tenure solve result into user-facing text.
    All values come directly from Python computation. Zero LLM math.
    """
    indicative_note = " *(indicative)*" if is_indicative else ""
    p_str = format_rupees(principal)
    emi_str = format_rupees(target_emi)

    # ── Case 1: Infeasible (target EMI <= monthly interest floor) ─────────────
    if not result.get("feasible"):
        monthly_floor = result.get("monthly_interest_floor", round(principal * (annual_rate / 1200.0), 2))
        floor_str = format_rupees(monthly_floor)
        lines = [
            "**Target EMI cannot be achieved**",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Loan Amount | {p_str} |",
            f"| Target EMI | {emi_str} |",
            f"| Applicable Interest Rate | {annual_rate:.2f}% p.a. ({source_label}) |",
            f"| Monthly Interest on Principal | {floor_str} |",
            "",
            f"Your target EMI of {emi_str} is below the monthly interest of {floor_str} accruing on the {p_str} principal.",
            "",
            f"Therefore, no finite repayment tenure can repay this loan at this interest rate with an EMI of {emi_str}.",
            "",
            "To make the loan feasible, you would need to:",
            f"  • Increase the monthly EMI (must exceed {floor_str})",
            "  • Reduce the loan amount",
            "  • Use a lower applicable interest rate if an eligible product offers one",
        ]
        if is_indicative:
            lines.append("")
            lines.append(f"> ℹ️  {source_label}")
        return "\n".join(lines)

    # ── Case 2: Feasible ─────────────────────────────────────────────────────
    exact_months  = result.get("exact_tenure_months", 0)
    whole_yr      = result.get("whole_year_tenure", 0)
    whole_months  = result.get("whole_year_months", 0)
    emi_whole     = result.get("emi_at_whole_year_tenure", 0.0)
    exact_dec     = result.get("exact_tenure_years_decimal", 0.0)
    exceeds_max   = result.get("exceeds_product_max", False)
    max_t         = result.get("max_tenure_years") or max_product_tenure
    emi_at_max    = result.get("emi_at_max_tenure")

    lines = [f"**Target EMI Tenure — {source_label}{indicative_note}**", ""]
    lines.append(
        f"To achieve a monthly EMI ≤ {emi_str} on a principal of "
        f"{p_str} @ {annual_rate:.2f}% p.a.:\n"
    )
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Minimum Exact Tenure Needed | {exact_months} months ({exact_dec:.2f} years) |")
    lines.append(f"| Nearest Whole-Year Tenure | **{whole_yr} years** ({whole_months} months) |")
    lines.append(f"| **Actual EMI at {whole_yr} years** | **{format_rupees(emi_whole)}** |")

    if exceeds_max and max_t:
        lines.append(f"| Product Maximum Tenure | {max_t} years ({max_t * 12} months) |")
        if emi_at_max:
            lines.append(f"| Actual EMI at Product Maximum ({max_t} yrs) | {format_rupees(emi_at_max)} |")
        lines.append("")
        lines.append(
            f"> ⚠️  **Product Constraint**: The required tenure of {whole_yr} years exceeds this "
            f"product's maximum allowed tenure of {max_t} years. "
            f"The target EMI of {emi_str} cannot be achieved within this product's limits."
        )
        if emi_at_max:
            lines.append(
                f"> At the maximum permitted tenure of {max_t} years, the monthly EMI would be **{format_rupees(emi_at_max)}**."
            )

    if is_indicative:
        lines.append("")
        lines.append(f"> ℹ️  {source_label}")

    return "\n".join(lines)


def render_dti_result(
    dti_pct: float, monthly_income: float, existing_emi: float,
    new_emi: float, threshold_pct: float, category: str,
) -> str:
    status = "Within limit" if dti_pct <= threshold_pct else "Exceeds limit"
    total_obligation = existing_emi + new_emi
    lines = [
        "**DTI (Debt-to-Income) Ratio Calculation**", "",
        "| Field | Value |", "|---|---|",
        f"| Monthly Income | Rs.{monthly_income:,.2f} |",
        f"| Existing Monthly EMIs | Rs.{existing_emi:,.2f} |",
        f"| Proposed New EMI | Rs.{new_emi:,.2f} |",
        f"| **Total Monthly Obligation** | **Rs.{total_obligation:,.2f}** |",
        f"| **DTI Ratio** | **{dti_pct:.1f}%** |",
        f"| Threshold for {category} | {threshold_pct:.0f}% |",
        f"| Status | {status} |",
    ]
    return "\n".join(lines)


def render_counter_offer(counter_offer: Dict[str, Any]) -> str:
    if not counter_offer:
        return "No alternative terms could be computed with current parameters."
    ctype = counter_offer.get("type", "")
    prod  = counter_offer.get("product_name", "")
    type_label = {
        "tenure_extension":           "Tenure Extension",
        "amount_reduction":           "Principal Reduction",
        "cross_category_alternative": "Alternative Product",
    }.get(ctype, "Alternative Terms")
    lines = [f"**Counter-Offer - {prod}** ({type_label})", "", "| Field | Value |", "|---|---|"]
    lines.append(f"| Loan Amount | Rs.{counter_offer.get('new_amount', 0):,.2f} |")
    lines.append(f"| Repayment Tenure | {counter_offer.get('new_tenure_years', 0)} years |")
    lines.append(f"| Monthly EMI | Rs.{counter_offer.get('new_emi', 0):,.2f} |")
    lines.append(f"| DTI Ratio | {counter_offer.get('new_dti', 0):.1f}% |")
    lines.append(f"| DTI Threshold | {counter_offer.get('dti_threshold_pct', 55):.0f}% |")
    lines.append("")
    lines.append(counter_offer.get("message", ""))
    return "\n".join(lines)


def render_affordability(
    max_loan: float, monthly_income: float, existing_emi: float,
    rate: float, tenure_years: int, dti_cap: float,
    source_label: str, is_indicative: bool = False,
) -> str:
    indicative_note = " *(indicative)*" if is_indicative else ""
    lines = [
        f"**Maximum Eligible Loan Amount - {source_label}{indicative_note}**", "",
        "| Field | Value |", "|---|---|",
        f"| Monthly Income | Rs.{monthly_income:,.2f} |",
        f"| Existing Monthly EMIs | Rs.{existing_emi:,.2f} |",
        f"| Rate | {rate:.2f}% p.a. |",
        f"| Tenure | {tenure_years} years |",
        f"| DTI Cap | {dti_cap:.0f}% |",
        f"| **Maximum Loan Amount** | **Rs.{max_loan:,.2f}** |",
    ]
    if is_indicative:
        lines.append(f"\n> {source_label}")
    return "\n".join(lines)
