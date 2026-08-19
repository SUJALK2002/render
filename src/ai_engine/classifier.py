"""
Loan Product Intent & Taxonomy Classifier for LoanLead AI.

Enforces strict commercial banking taxonomy separation (RBI / Federal Reserve standards),
ensuring queries mentioning academic studies, college, tuition fees, and university admissions
are strictly categorized under Education Loans, while general multi-purpose financing
is categorized under Personal Loans.
"""

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Canonical 8 Loan Categories
CATEGORY_EDUCATION = "Education Loan"
CATEGORY_PERSONAL = "Personal Loan"
CATEGORY_HOME = "Home Loan"
CATEGORY_VEHICLE = "Vehicle Loan"
CATEGORY_BUSINESS = "Business Loan"
CATEGORY_GOLD = "Gold Loan"
CATEGORY_LAP = "Loan Against Property"
CATEGORY_SPECIAL = "Special / Micro-Loan"

# Strict Taxonomy Keyword Lexicons
EDUCATION_KEYWORDS = [
    r'\bstudy\b', r'\bstudying\b', r'\bstudies\b', r'\buniversity\b', r'\bcollege\b',
    r'\btuition\b', r'\bstudent\b', r'\bmba\b', r'\bstem\b', r'\bdegree\b',
    r'\bsemester\b', r'\bcampus\b', r'\badmission\b', r'\bgre\b', r'\bgmat\b',
    r'\btoefl\b', r'\bielts\b', r'\bbachelor\b', r'\bmaster\b', r'\bmasters\b',
    r'\bphd\b', r'\bacademic\b', r'\bschool fees\b', r'\bcollege fees\b',
    r'\buniversity fees\b', r'\btuition fees\b', r'\boverseas study\b',
    r'\bstudy abroad\b', r'\bpilot training\b', r'\bmbbs\b', r'\bcourse fee\b'
]

PERSONAL_KEYWORDS = [
    r'\btravel\b', r'\bvacation\b', r'\bholiday\b', r'\bwedding\b', r'\bmarriage\b',
    r'\blifestyle\b', r'\bpersonal expense\b', r'\bgeneral expense\b',
    r'\bgeneral expenses\b', r'\bshopping\b', r'\bmedical emergency\b',
    r'\bhospital\b', r'\bhospitalization\b', r'\bdebt consolidation\b',
    r'\bcredit card balance\b', r'\bcredit card\b', r'\bpersonal loan\b',
    r'\bunsecured cash\b', r'\bhome relocation\b', r'\bpersonal need\b',
    r'\bhousehold expense\b'
]

HOME_KEYWORDS = [
    r'\bhome\b', r'\bhouse\b', r'\bhousing\b', r'\bmortgage\b', r'\bflat\b',
    r'\bapartment\b', r'\bplot\b', r'\bconstruction\b', r'\brenovation\b',
    r'\bhome extension\b', r'\bnri home\b', r'\bpmay\b', r'\bbuilder\b'
]

VEHICLE_KEYWORDS = [
    r'\bvehicle\b', r'\bcar\b', r'\bauto\b', r'\bev\b', r'\belectric vehicle\b',
    r'\bbike\b', r'\bscooter\b', r'\btwo wheeler\b', r'\bfour wheeler\b',
    r'\bcommercial fleet\b', r'\brideshare\b', r'\btaxi\b'
]

BUSINESS_KEYWORDS = [
    r'\bbusiness\b', r'\bcommercial\b', r'\bmsme\b', r'\bsme\b', r'\bworking capital\b',
    r'\bstartup\b', r'\binvoice\b', r'\bmachinery\b', r'\btrade\b', r'\bvendor\b',
    r'\bpos\b', r'\bmerchant\b', r'\bclinic expansion\b', r'\bexporter\b'
]

GOLD_KEYWORDS = [
    r'\bgold\b', r'\bjewellery\b', r'\bjewelry\b', r'\bsgb\b', r'\bornament\b',
    r'\bornaments\b', r'\bbullion\b', r'\bsovereign gold\b'
]

LAP_KEYWORDS = [
    r'\blap\b', r'\bloan against property\b', r'\bmortgage property\b',
    r'\blrd\b', r'\blease rental\b', r'\bproperty equity\b', r'\bcommercial lap\b'
]

SPECIAL_KEYWORDS = [
    r'\bmicro\b', r'\bkisan\b', r'\bkcc\b', r'\bartisan\b', r'\brooftop solar\b',
    r'\bdisaster relief\b', r'\bflood relief\b', r'\bgig worker\b', r'\bfreelancer\b',
    r'\bhandloom\b', r'\bjlg\b'
]


def classify_loan_intent(message: str, current_profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Analyzes customer message text to extract canonical loan intent and taxonomy flags.
    Prioritizes academic keywords to strictly isolate Education Loans from Personal Loans.
    """
    if not message or not message.strip():
        purpose = current_profile.get("loan_purpose") if current_profile else None
        return {
            "category": purpose or CATEGORY_PERSONAL,
            "confidence": 0.5,
            "is_education": purpose == CATEGORY_EDUCATION,
            "is_personal": purpose == CATEGORY_PERSONAL,
            "moratorium_applicable": purpose == CATEGORY_EDUCATION,
            "mandatory_coapplicant": purpose == CATEGORY_EDUCATION,
            "tax_deduction_80e": purpose == CATEGORY_EDUCATION
        }

    text = message.lower().strip()

    # 1. Check Education Loan intent FIRST (highest priority taxonomy rule)
    for kw in EDUCATION_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_EDUCATION,
                "confidence": 0.95,
                "is_education": True,
                "is_personal": False,
                "moratorium_applicable": True,
                "mandatory_coapplicant": True,
                "tax_deduction_80e": True,
                "matched_pattern": kw,
                "regulatory_guidelines": (
                    "Education Loan governed by RBI IBA Model Scheme: Course Moratorium (Course Duration + 6-12 mos) applies. "
                    "Mandatory parental/guardian co-applicant. Interest eligible for Section 80E tax deduction."
                )
            }

    # 2. Check Home Loan intent
    for kw in HOME_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_HOME,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": "construction" in text,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Home Loan: Section 24(b) & 80C tax benefits. LTV up to 80-90%."
            }

    # 3. Check Vehicle / EV Loan intent
    for kw in VEHICLE_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_VEHICLE,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": False,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Vehicle Loan: Hypothecation lien on RC. Concessional rates for EVs."
            }

    # 4. Check Business Loan intent
    for kw in BUSINESS_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_BUSINESS,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": "machinery" in text or "startup" in text,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Business Loan: CGTMSE collateral-free guarantee eligible up to ₹2 Crore."
            }

    # 5. Check Gold Loan intent
    for kw in GOLD_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_GOLD,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": False,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Gold Loan: RBI 75% LTV cap on hallmarked 18k-24k gold ornaments."
            }

    # 6. Check LAP intent
    for kw in LAP_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_LAP,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": False,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Loan Against Property: Max 60-65% LTV on clear marketable property."
            }

    # 7. Check Special / Micro Loan intent
    for kw in SPECIAL_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_SPECIAL,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": False,
                "moratorium_applicable": "disaster" in text or "kisan" in text,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Special / Priority Micro-Credit: 0% processing fee, government subventions."
            }

    # 8. Check Personal Loan intent
    for kw in PERSONAL_KEYWORDS:
        if re.search(kw, text):
            return {
                "category": CATEGORY_PERSONAL,
                "confidence": 0.95,
                "is_education": False,
                "is_personal": True,
                "moratorium_applicable": False,
                "mandatory_coapplicant": False,
                "tax_deduction_80e": False,
                "matched_pattern": kw,
                "regulatory_guidelines": "Unsecured Personal Loan: Immediate EMI start next month. No study moratorium."
            }

    # Fallback to existing profile purpose or Personal Loan default
    if current_profile and current_profile.get("loan_purpose"):
        existing_cat = current_profile.get("loan_purpose")
        return {
            "category": existing_cat,
            "confidence": 0.7,
            "is_education": existing_cat == CATEGORY_EDUCATION,
            "is_personal": existing_cat == CATEGORY_PERSONAL,
            "moratorium_applicable": existing_cat == CATEGORY_EDUCATION,
            "mandatory_coapplicant": existing_cat == CATEGORY_EDUCATION,
            "tax_deduction_80e": existing_cat == CATEGORY_EDUCATION
        }

    return {
        "category": CATEGORY_PERSONAL,
        "confidence": 0.5,
        "is_education": False,
        "is_personal": True,
        "moratorium_applicable": False,
        "mandatory_coapplicant": False,
        "tax_deduction_80e": False
    }
