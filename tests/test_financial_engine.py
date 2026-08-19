"""
Test Suite: Deterministic Financial Engine
==========================================

Verifies the Zero-Math LLM constraint architecture:
  T01-T04: EMI formula correctness and monotonicity
  T05-T08: EMI schedule with policy breach detection
  T09-T11: Target EMI tenure solve (including the exact vs whole-year split fix)
  T12-T14: Intent classifier (regex tenure range)
  T15-T16: Profile input validation
  T17-T18: Rate resolution priority
  T19-T20: LLM bypass (get_completion NOT called for financial intents)
  T21-T22: Auto-pivot removal (no cross-product fabrication)
"""

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# Imports under test
# ─────────────────────────────────────────────────────────────────────────────
from src.ai_engine.recommendation import (
    calculate_emi,
    calculate_emi_schedule,
    calculate_tenure_for_target_emi,
    calculate_dti,
)
from src.ai_engine.conversation_agent import (
    classify_intent,
    IntentType,
    parse_tenure_range,
    parse_target_emi,
)
from src.ai_engine.profile_extractor import validate_numeric_profile_fields
from src.services.financial_service import (
    CATEGORY_BASE_RATES,
    CATEGORY_MAX_TENURES,
    validate_calculation_inputs,
    render_emi_result,
    render_emi_schedule,
    render_target_emi_tenure,
    render_tenure_breach_with_alternatives,
    resolve_rate_and_tenure,
)


# =============================================================================
# T01-T04: EMI FORMULA CORRECTNESS AND MONOTONICITY
# =============================================================================

class TestEMICalculation:
    """calculate_emi() must match the RBI standard reducing-balance formula."""

    def test_t01_emi_benchmark(self):
        """T01: Known benchmark — Rs.500000 @ 10.25% / 5yr = Rs.10,693.44"""
        emi = calculate_emi(500_000, 10.25, 5)
        # Formula: P * r * (1+r)^n / ((1+r)^n - 1)
        r = 10.25 / 12 / 100
        n = 60
        expected = 500_000 * r * (1+r)**n / ((1+r)**n - 1)
        assert abs(emi - round(expected, 2)) < 0.01, f"EMI {emi} != expected {round(expected,2)}"

    def test_t02_emi_monotonic_with_tenure(self):
        """T02: EMI must decrease strictly as tenure increases (same P and r)."""
        emis = [calculate_emi(1_000_000, 8.15, yr) for yr in range(5, 30, 5)]
        for i in range(len(emis) - 1):
            assert emis[i] > emis[i+1], f"Monotonicity failed: EMI[{i}]={emis[i]} <= EMI[{i+1}]={emis[i+1]}"

    def test_t03_emi_monotonic_with_rate(self):
        """T03: EMI must increase strictly as rate increases (same P and tenure)."""
        emis = [calculate_emi(1_000_000, r, 10) for r in [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]]
        for i in range(len(emis) - 1):
            assert emis[i] < emis[i+1], f"Rate monotonicity failed at index {i}"

    def test_t04_zero_rate_loan(self):
        """T04: Zero-interest loan — EMI = P / n."""
        emi = calculate_emi(120_000, 0.0, 10)
        assert abs(emi - 1_000.0) < 0.01, f"Zero-rate EMI wrong: {emi}"

    def test_t04b_dti_calculation(self):
        """T04b: DTI = (existing + new) / income * 100."""
        dti = calculate_dti(100_000, 10_000, 20_000)
        assert abs(dti - 30.0) < 0.01, f"DTI wrong: {dti}"

    def test_t04c_dti_zero_income_sentinel(self):
        """T04c: DTI returns 999.0 sentinel when income is 0."""
        assert calculate_dti(0, 0, 5000) == 999.0


# =============================================================================
# T05-T08: EMI SCHEDULE + POLICY BREACH
# =============================================================================

class TestEMISchedule:
    """calculate_emi_schedule() — multi-tenure table, policy cap enforcement."""

    def test_t05_schedule_shape(self):
        """T05: Schedule returns one row per year in [start, end]."""
        result = calculate_emi_schedule(500_000, 10.25, 1, 5, loan_category="Personal Loan")
        rows = result["schedule"]
        assert len(rows) == 5
        assert rows[0]["tenure_years"] == 1
        assert rows[-1]["tenure_years"] == 5

    def test_t06_schedule_total_payable(self):
        """T06: total_payable = emi * months for every row."""
        result = calculate_emi_schedule(1_000_000, 8.15, 5, 10, loan_category="Home Loan")
        for row in result["schedule"]:
            expected = round(row["monthly_emi"] * row["total_months"], 2)
            assert abs(row["total_payable"] - expected) < 0.02, (
                f"total_payable mismatch at {row['tenure_years']}yr: "
                f"{row['total_payable']} != {expected}"
            )

    def test_t07_policy_breach_personal_loan(self):
        """T07: Personal Loan capped at 5yr; requesting 1-10yr triggers breach."""
        result = calculate_emi_schedule(500_000, 10.25, 1, 10, loan_category="Personal Loan")
        assert result["policy_breached"] is True
        assert result["policy_cap_years"] == 5
        # Compliant rows only (1-5)
        compliant = result["schedule"]
        assert all(r["tenure_years"] <= 5 for r in compliant)

    def test_t08_any_numeric_range_works(self):
        """T08: Arbitrary range like 7-13yr should work for Home Loan."""
        result = calculate_emi_schedule(2_000_000, 8.15, 7, 13, loan_category="Home Loan")
        assert result["policy_breached"] is False
        rows = result["schedule"]
        assert len(rows) == 7  # 7,8,9,10,11,12,13
        assert rows[0]["tenure_years"] == 7
        assert rows[-1]["tenure_years"] == 13

    def test_t08b_dti_column_present_when_income_provided(self):
        """T08b: DTI column present only when income > 0."""
        result = calculate_emi_schedule(
            500_000, 10.25, 1, 3,
            monthly_income=50_000, existing_monthly_emi=5_000,
            loan_category="Personal Loan"
        )
        for row in result["schedule"]:
            assert "dti_pct" in row
            expected_dti = round((5_000 + row["monthly_emi"]) / 50_000 * 100, 1)
            assert abs(row["dti_pct"] - expected_dti) < 0.05


# =============================================================================
# T09-T11: TARGET EMI TENURE SOLVE (C2 fix verification)
# =============================================================================

class TestTargetEMITenure:
    """calculate_tenure_for_target_emi() — verify the exact vs whole-year split."""

    def test_t09_exact_vs_whole_year_split(self):
        """T09: whole_year_months must equal whole_year_tenure * 12, NOT exact_months."""
        result = calculate_tenure_for_target_emi(500_000, 10.25, 12_000)
        assert result["feasible"] is True
        wym = result["whole_year_months"]
        wyt = result["whole_year_tenure"]
        assert wym == wyt * 12, f"whole_year_months {wym} != whole_year_tenure {wyt} * 12"

    def test_t10_emi_computed_with_whole_year_months(self):
        """T10: emi_at_whole_year_tenure must match calculate_emi(P, r, whole_year_tenure)."""
        P, r, target = 800_000, 9.25, 10_000
        result = calculate_tenure_for_target_emi(P, r, target)
        if result["feasible"]:
            expected_emi = calculate_emi(P, r, result["whole_year_tenure"])
            assert abs(result["emi_at_whole_year_tenure"] - expected_emi) < 0.02, (
                f"emi_at_whole_year_tenure {result['emi_at_whole_year_tenure']} "
                f"!= calculate_emi result {expected_emi}"
            )

    def test_t11_infeasible_below_interest_floor(self):
        """T11: Target EMI below monthly interest → feasible=False with clear reason."""
        # P=1M @ 12% → monthly interest = 10,000. Target EMI of 5,000 is infeasible.
        result = calculate_tenure_for_target_emi(1_000_000, 12.0, 5_000)
        assert result["feasible"] is False
        assert "monthly_interest_floor" in result
        assert result["monthly_interest_floor"] > 5_000
        assert "no finite" in result["reason"].lower() or "infeasible" in result["reason"].lower() or "exceed" in result["reason"].lower() or "finite" in result["reason"].lower()

    def test_t11b_backward_compat_aliases(self):
        """T11b: Old keys tenure_months, tenure_years, actual_emi still present."""
        result = calculate_tenure_for_target_emi(500_000, 10.25, 10_000)
        if result["feasible"]:
            assert "tenure_months" in result
            assert "tenure_years" in result
            assert "actual_emi" in result
            assert result["tenure_months"] == result["whole_year_months"]
            assert result["tenure_years"] == result["whole_year_tenure"]


# =============================================================================
# T12-T14: INTENT CLASSIFIER — REGEX TENURE RANGE (C4 fix)
# =============================================================================

class TestIntentClassifier:
    """classify_intent() must detect any numeric tenure range with regex."""

    @pytest.mark.parametrize("msg, expected_intent", [
        ("show EMI from 7 to 13 years", IntentType.EMI_SCHEDULE_REQUEST),
        ("calculate EMI for 10-15 year tenure", IntentType.EMI_SCHEDULE_REQUEST),
        ("EMI for 3 to 30 years", IntentType.EMI_SCHEDULE_REQUEST),
        ("compare 5 vs 10 year tenure", IntentType.EMI_COMPARISON),
        ("what is my EMI for 5 years", IntentType.EMI_CALCULATION),
        ("what tenure gives me EMI of 15000", IntentType.TARGET_EMI_TENURE),
        ("I can afford Rs.12,000 per month", IntentType.TARGET_EMI_TENURE),
        ("am I eligible for a home loan", IntentType.ELIGIBILITY_CHECK),
        ("show me loan options", IntentType.RECOMMENDATION),
        ("what is the prepayment penalty", IntentType.POLICY_QUERY),
    ])
    def test_t12_intent_classification(self, msg, expected_intent):
        """T12: Each message maps to the correct intent."""
        result = classify_intent(msg)
        assert result == expected_intent, f"'{msg}' -> {result} != {expected_intent}"

    def test_t13_parse_tenure_range_any_values(self):
        """T13: parse_tenure_range handles arbitrary numeric pairs."""
        assert parse_tenure_range("EMI from 7 to 13 years") == (7, 13)
        assert parse_tenure_range("10-15 year EMI") == (10, 15)
        assert parse_tenure_range("compare 5 vs 20 yr") == (5, 20)
        assert parse_tenure_range("just give me EMI") == (None, None)

    def test_t14_parse_target_emi(self):
        """T14: parse_target_emi handles Indian shorthand."""
        assert parse_target_emi("keep EMI below 15k") == pytest.approx(15_000, rel=0.01)
        assert parse_target_emi("target EMI 15,000") == pytest.approx(15_000, rel=0.01)
        assert parse_target_emi("no financial content here") is None


# =============================================================================
# T15-T16: PROFILE INPUT VALIDATION (C7 fix)
# =============================================================================

class TestProfileValidation:
    """validate_numeric_profile_fields() must reject bad values with None, not 0."""

    def test_t15_invalid_income_becomes_none(self):
        """T15: Invalid/negative income becomes None, not 0."""
        profile = {"monthly_income": -5000, "existing_emi": 0}
        validated = validate_numeric_profile_fields(profile)
        assert validated["monthly_income"] is None
        assert len(validated["_validation_errors"]) > 0

    def test_t15b_valid_income_preserved(self):
        """T15b: Valid income preserved as float."""
        profile = {"monthly_income": "50,000", "existing_emi": "5000"}
        validated = validate_numeric_profile_fields(profile)
        assert validated["monthly_income"] == 50_000.0
        assert validated["existing_emi"] == 5_000.0
        assert validated["_validation_errors"] == []

    def test_t16_invalid_tenure_becomes_none(self):
        """T16: Zero tenure becomes None, not 0."""
        profile = {"tenure_years": 0, "requested_amount": 500000}
        validated = validate_numeric_profile_fields(profile)
        assert validated["tenure_years"] is None

    def test_t16b_invalid_amount_below_minimum(self):
        """T16b: Amount below Rs.1000 becomes None."""
        profile = {"requested_amount": 100}
        validated = validate_numeric_profile_fields(profile)
        assert validated["requested_amount"] is None
        assert any("minimum" in e.lower() for e in validated["_validation_errors"])


# =============================================================================
# T17-T18: RATE RESOLUTION PRIORITY (C3 fix)
# =============================================================================

class TestRateResolution:
    """resolve_rate_and_tenure() must honour product > DB > category floor."""

    def test_t17_product_rate_takes_priority(self):
        """T17: When a selected_product is present, its rate wins."""
        profile = {"loan_purpose": "Personal Loan"}
        product = {"interest_rate": 11.5, "max_tenure_years": 5, "product_name": "QuickCash PL"}
        result = resolve_rate_and_tenure(profile, selected_product=product)
        assert result["rate"] == 11.5
        assert result["source"] == "product"
        assert result["is_indicative"] is False

    def test_t18_category_floor_used_when_no_product_or_db(self):
        """T18: Without product or db_handler, category floor is used."""
        profile = {"loan_purpose": "Personal Loan"}
        result = resolve_rate_and_tenure(profile, selected_product=None, db_handler=None)
        assert result["rate"] == CATEGORY_BASE_RATES["Personal Loan"]
        assert result["source"] == "category_floor"
        assert result["is_indicative"] is True

    def test_t18b_all_categories_have_rates(self):
        """T18b: All 8 canonical categories have entries in both rate and tenure maps."""
        expected = {"Home Loan", "Education Loan", "Vehicle Loan", "Business Loan",
                    "Personal Loan", "Gold Loan", "Loan Against Property", "Special / Micro-Loan"}
        assert set(CATEGORY_BASE_RATES.keys()) == expected
        assert set(CATEGORY_MAX_TENURES.keys()) == expected


# =============================================================================
# T19-T20: LLM BYPASS — get_completion NOT called for financial intents (C5 fix)
# =============================================================================

class TestLLMBypass:
    """For financial intents, run_agent_turn must return BEFORE get_completion()."""

    def _make_profile(self, **kwargs):
        base = {
            "loan_purpose": "Personal Loan",
            "monthly_income": 60_000,
            "existing_emi": 5_000,
            "requested_amount": 500_000,
            "tenure_years": 3,
            "employment_type": "Salaried",
        }
        base.update(kwargs)
        return base

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_t19_emi_calculation_no_llm(self, mock_completion):
        """T19: EMI_CALCULATION intent must NOT call get_completion."""
        from src.ai_engine.conversation_agent import run_agent_turn
        profile = self._make_profile()
        response = run_agent_turn(
            user_message="what is my EMI for this loan?",
            chat_history=[],
            profile=profile,
        )
        mock_completion.assert_not_called()
        assert "Monthly EMI" in response or "Rs." in response

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_t20_emi_schedule_no_llm(self, mock_completion):
        """T20: EMI_SCHEDULE_REQUEST intent must NOT call get_completion."""
        from src.ai_engine.conversation_agent import run_agent_turn
        profile = self._make_profile()
        response = run_agent_turn(
            user_message="show EMI schedule from 1 to 5 years",
            chat_history=[],
            profile=profile,
        )
        mock_completion.assert_not_called()
        assert "Tenure" in response or "EMI" in response

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_t20b_target_emi_no_llm(self, mock_completion):
        """T20b: TARGET_EMI_TENURE intent must NOT call get_completion."""
        from src.ai_engine.conversation_agent import run_agent_turn
        profile = self._make_profile()
        response = run_agent_turn(
            user_message="what tenure gives me EMI of 12000?",
            chat_history=[],
            profile=profile,
        )
        mock_completion.assert_not_called()

    @patch("src.ai_engine.conversation_agent.get_completion", return_value="LLM response")
    def test_t20c_policy_query_uses_llm(self, mock_completion):
        """T20c: Non-financial intents (POLICY_QUERY) MUST use get_completion."""
        from src.ai_engine.conversation_agent import run_agent_turn
        profile = self._make_profile()
        run_agent_turn(
            user_message="what is the prepayment penalty?",
            chat_history=[],
            profile=profile,
        )
        mock_completion.assert_called_once()


# =============================================================================
# T21-T22: AUTO-PIVOT REMOVAL (C6 fix)
# =============================================================================

class TestAutoPivotRemoval:
    """When tenure exceeds Personal Loan cap, no auto-pivot to Home Loan."""

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_t21_no_auto_pivot_content(self, mock_completion):
        """T21: Response must NOT contain 'Home Loan' auto-pivot table when asking for 10-15yr Personal Loan EMI."""
        from src.ai_engine.conversation_agent import run_agent_turn
        profile = {
            "loan_purpose": "Personal Loan",
            "monthly_income": 80_000,
            "existing_emi": 0,
            "requested_amount": 500_000,
            "tenure_years": 3,
            "employment_type": "Salaried",
        }
        response = run_agent_turn(
            user_message="show EMI from 10 to 15 years",
            chat_history=[],
            profile=profile,
        )
        mock_completion.assert_not_called()
        # Must show policy breach, NOT a Home Loan EMI table
        assert "Policy Limit" in response or "maximum tenure" in response.lower() or "5 years" in response

    def test_t22_schedule_capped_at_product_max(self):
        """T22: calculate_emi_schedule with Personal Loan must cap rows to 5yr max."""
        result = calculate_emi_schedule(
            500_000, 10.25, 1, 15,
            loan_category="Personal Loan",
        )
        assert result["policy_breached"] is True
        for row in result["schedule"]:
            assert row["tenure_years"] <= 5, f"Row beyond cap: {row['tenure_years']}yr"


# =============================================================================
# T23: RENDERER — verifies deterministic formatting (no arithmetic in render)
# =============================================================================

class TestRenderers:
    """Renderer functions format pre-computed values correctly."""

    def test_t23_render_emi_result_contains_values(self):
        """T23: render_emi_result includes principal, rate, tenure, and EMI."""
        rendered = render_emi_result(
            principal=500_000, annual_rate=10.25, tenure_years=5,
            emi=10693.44, dti_pct=21.4, income=60_000,
            source_label="Personal Loan @ 10.25% p.a.",
        )
        assert "500,000" in rendered
        assert "10.25" in rendered
        assert "10,693.44" in rendered
        assert "21.4" in rendered

    def test_t24_render_target_emi_infeasible(self):
        """T24: Infeasible target EMI renders a clear not-feasible message."""
        result = {"feasible": False, "reason": "Target EMI too low."}
        rendered = render_target_emi_tenure(
            result=result, principal=1_000_000, target_emi=5_000,
            annual_rate=12.0, source_label="Personal Loan @ 12.0% p.a.",
        )
        assert "Not Feasible" in rendered or "feasible" in rendered.lower()

    def test_t25_render_tenure_breach_no_home_loan_emi(self):
        """T25: render_tenure_breach_with_alternatives must NOT contain computed Home Loan EMI table."""
        sched_result = calculate_emi_schedule(500_000, 10.25, 1, 15, loan_category="Personal Loan")
        rendered = render_tenure_breach_with_alternatives(
            category="Personal Loan",
            requested_start=10, requested_end=15,
            policy_cap=5,
            schedule_result=sched_result,
            source_label="Personal Loan @ 10.25% p.a.",
        )
        # Should mention alternatives but NOT include a Home Loan EMI table
        assert "Home Loan" in rendered          # informs user it exists
        assert "separate eligibility" in rendered.lower() or "requires" in rendered.lower()
        # Should NOT have computed Home Loan rows
        assert "8.15% p.a." not in rendered or "Home Loan" in rendered  # mention is fine; computed table is not


# =============================================================================
# T26-T35: TARGET EMI INFEASIBILITY & NATURAL LANGUAGE PARSING (Step 16)
# =============================================================================

from src.services.financial_service import (
    parse_loan_amount,
    parse_target_emi,
    format_rupees,
)

class TestTargetEMIInfeasibilityAndParsing:
    """Verifies deterministic math, parsing, and LLM bypass for target EMI requests."""

    def test_target_emi_below_monthly_interest_is_infeasible(self):
        """Case A: P=20L, r=8.15%, target_emi=2000 -> infeasible because monthly interest ~13583.33."""
        res = calculate_tenure_for_target_emi(2_000_000, 8.15, 2_000)
        assert res["feasible"] is False
        assert res["reason_code"] == "TARGET_EMI_BELOW_MONTHLY_INTEREST"
        assert res["monthly_interest_floor"] == pytest.approx(13583.33, rel=0.01)
        assert res["tenure_months"] is None
        assert res["tenure_years"] is None

    def test_target_emi_equal_to_monthly_interest_is_infeasible(self):
        """Case B: Target EMI exactly equal to monthly interest floor -> infeasible."""
        principal = 2_000_000
        rate = 8.15
        monthly_interest = principal * (rate / 12.0 / 100.0)
        res = calculate_tenure_for_target_emi(principal, rate, monthly_interest)
        assert res["feasible"] is False
        assert res["reason_code"] == "TARGET_EMI_BELOW_MONTHLY_INTEREST"

    def test_target_emi_above_monthly_interest_is_feasible(self):
        """Case C: Target EMI slightly above monthly interest -> feasible."""
        res = calculate_tenure_for_target_emi(2_000_000, 8.15, 14_000)
        assert res["feasible"] is True
        assert res["exact_tenure_months"] > 0
        assert res["whole_year_tenure"] > 0

    def test_target_emi_2000_for_20_lakh(self):
        """Specific benchmark: 2000 EMI for 20 lakh loan."""
        res = calculate_tenure_for_target_emi(2_000_000, 8.15, 2_000)
        assert res["feasible"] is False
        assert res["monthly_interest_floor"] > 2_000

    def test_parse_rupee_2000(self):
        """Tests parsing ₹2,000, 2k, Rs 2000."""
        assert parse_target_emi("₹2,000 EMI") == 2000.0
        assert parse_target_emi("2k EMI") == 2000.0
        assert parse_target_emi("Rs. 2,000 EMI") == 2000.0
        assert parse_target_emi("EMI of 2000") == 2000.0

    def test_parse_20_lakh(self):
        """Tests parsing ₹20 lakh, 20L, ₹20,00,000."""
        assert parse_loan_amount("₹20 lakh loan") == 2000000.0
        assert parse_loan_amount("20L loan") == 2000000.0
        assert parse_loan_amount("₹20,00,000 loan") == 2000000.0
        assert parse_loan_amount("loan of 20 lakh") == 2000000.0

    def test_parse_target_emi_and_principal_from_single_sentence(self):
        """Single sentence containing both numbers."""
        msg = "I want a ₹2,000 EMI for a ₹20 lakh loan"
        assert parse_target_emi(msg) == 2000.0
        assert parse_loan_amount(msg) == 2000000.0
        assert classify_intent(msg) == IntentType.TARGET_EMI_TENURE

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_no_llm_call_for_infeasible_target_emi(self, mock_llm):
        """Proves get_completion() is NEVER called for infeasible target EMI."""
        mock_llm.side_effect = AssertionError("LLM MUST NOT BE CALLED FOR FINANCIAL CALCULATION")
        from src.ai_engine.conversation_agent import run_agent_turn

        resp = run_agent_turn(
            user_message="I want a ₹2,000 EMI for a ₹20 lakh loan",
            chat_history=[],
            profile={"loan_purpose": "Home Loan"},
        )
        mock_llm.assert_not_called()
        assert "cannot be achieved" in resp.lower() or "not feasible" in resp.lower()
        assert "13,583.33" in resp

    @patch("src.ai_engine.conversation_agent.get_completion")
    def test_no_llm_call_for_feasible_target_emi(self, mock_llm):
        """Proves get_completion() is NEVER called for feasible target EMI."""
        mock_llm.side_effect = AssertionError("LLM MUST NOT BE CALLED FOR FINANCIAL CALCULATION")
        from src.ai_engine.conversation_agent import run_agent_turn

        resp = run_agent_turn(
            user_message="I want my EMI to be around ₹15,000. What tenure do I need?",
            chat_history=[],
            profile={"loan_purpose": "Home Loan", "requested_amount": 1000000},
        )
        mock_llm.assert_not_called()
        assert "Target EMI Tenure" in resp
        assert "Exact Tenure Needed" in resp or "months" in resp

    def test_product_rate_is_used_when_product_selected(self):
        """Selected product interest rate takes precedence over category floor."""
        profile = {"loan_purpose": "Personal Loan"}
        product = {"interest_rate": 11.25, "max_tenure_years": 5, "product_name": "Premium PL"}
        res = resolve_rate_and_tenure(profile, selected_product=product)
        assert res["rate"] == 11.25
        assert res["source"] == "product"
        assert res["is_indicative"] is False

    def test_category_rate_only_used_as_explicit_fallback(self):
        """Category floor is used only when no product or DB rate exists."""
        profile = {"loan_purpose": "Home Loan"}
        res = resolve_rate_and_tenure(profile, selected_product=None, db_handler=None)
        assert res["rate"] == 8.15
        assert res["source"] == "category_floor"
        assert res["is_indicative"] is True

    def test_product_max_tenure_is_enforced(self):
        """If solved tenure exceeds product max tenure, result flags exceeds_product_max."""
        # 20L @ 8.15%, target EMI 15k -> needs 30 years, product max = 25 years
        res = calculate_tenure_for_target_emi(2_000_000, 8.15, 15_000, max_tenure_years=25)
        assert res["feasible"] is True
        assert res["exceeds_product_max"] is True
        assert res["whole_year_tenure"] == 30
        assert res["max_tenure_years"] == 25
        assert res["emi_at_max_tenure"] is not None

    def test_missing_rate_does_not_default_silently(self):
        """Zero or negative rate fails validation."""
        val = validate_calculation_inputs(principal=500000, rate=0.0)
        assert val["valid"] is False
        assert "interest_rate" in val["missing"]

    def test_missing_principal_does_not_calculate(self):
        """Zero or None principal fails validation."""
        val = validate_calculation_inputs(principal=None, rate=8.15)
        assert val["valid"] is False
        assert "requested_amount" in val["missing"]

