"""
Standalone Verification Script for Expanded Loan Product Catalog (80 Products across 8 Categories).
Tests data loading, schema integrity, audience segmentation, and profit margin analysis.
"""

from collections import Counter
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.database import db_handler


def test_expanded_catalog():
    print("==========================================================")
    print("  LOANLEAD AI - 80-PRODUCT EXPANDED CATALOG VERIFICATION  ")
    print("==========================================================\n")

    # 1. Initialize Database & Force Reseed from synthetic_loans.json
    db_handler.init_db()
    count = db_handler.seed_catalog_from_json(force_reseed=True)
    print(f"[1] Seeded catalog from JSON: Total {count} products inserted/updated.")
    assert count == 80, f"Expected 80 products, but found {count}"

    # 2. Retrieve All Loan Products
    all_products = db_handler.get_all_loan_products()
    assert len(all_products) == 80

    # 3. Category Distribution Analysis (8 Categories x 10 Variants each)
    expected_categories = [
        "Home", "Personal", "EV", "Business",
        "Debt Consolidation", "Instant Pre-Approved",
        "Emergency/Medical", "Equipment Finance"
    ]
    categories_found = Counter([p["category"] for p in all_products])

    print("\n[2] Category Distribution Breakdown:")
    for cat in expected_categories:
        cat_count = categories_found.get(cat, 0)
        print(f"    * {cat:<25}: {cat_count} sub-types")
        assert cat_count == 10, f"Category '{cat}' expected 10 sub-types, found {cat_count}"

    # 4. Target Audience Segmentation Check
    audiences = set(p.get("target_audience") for p in all_products)
    print(f"\n[3] Unique Target Audience Segments ({len(audiences)}):")
    for aud in sorted(audiences):
        aud_prods = [p["product_name"] for p in all_products if p.get("target_audience") == aud]
        print(f"    * {aud:<30} ({len(aud_prods)} products)")

    # 5. Schema & Field Validation Check
    print("\n[4] Validating schema constraints and financial rate parameters...")
    for idx, p in enumerate(all_products, 1):
        assert p.get("product_id"), f"Product {p} missing product_id"
        assert p.get("product_name"), f"Product {p} missing product_name"
        assert p.get("category") in expected_categories, f"Unknown category: {p.get('category')}"
        assert p.get("sub_type"), f"Product {p} missing sub_type"
        assert p.get("target_audience"), f"Product {p} missing target_audience"
        assert 5.0 <= float(p.get("interest_rate", 0)) <= 25.0, f"Invalid interest rate: {p.get('interest_rate')}"
        assert 1 <= int(p.get("max_tenure_years", 0)) <= 35, f"Invalid tenure: {p.get('max_tenure_years')}"
        assert float(p.get("min_income", 0)) > 0, f"Invalid min_income: {p.get('min_income')}"
        assert float(p.get("max_amount", 0)) > 0, f"Invalid max_amount: {p.get('max_amount')}"
        assert float(p.get("bank_margin_percent", 0)) > 0, f"Invalid bank_margin: {p.get('bank_margin_percent')}"
        assert 1 <= int(p.get("flexibility_score", 0)) <= 10, f"Invalid flexibility: {p.get('flexibility_score')}"

    print("    [OK] All 80 products pass strict numeric, tenure, and schema constraints.")

    # 6. Bank Profitability & Margin Queries
    high_margin_products = db_handler.get_high_profit_products(min_margin=3.0)
    print(f"\n[5] Bank Profitability Analysis:")
    print(f"    * Total high-profit products (margin >= 3.0%): {len(high_margin_products)}")
    for hp in high_margin_products[:5]:
        print(f"      - [{hp['product_id']}] {hp['product_name']} ({hp['category']}): Rate {hp['interest_rate']}% | Margin {hp['bank_margin_percent']}% | Audience: {hp['target_audience']}")

    # 7. Category Query Test (e.g., Equipment Finance & Debt Consolidation)
    equip_prods = db_handler.get_products_by_category("Equipment Finance")
    assert len(equip_prods) == 10
    debt_prods = db_handler.get_products_by_category("Debt Consolidation")
    assert len(debt_prods) == 10
    print(f"\n[6] Verified Category Sub-Queries (Equipment Finance: {len(equip_prods)}, Debt Consolidation: {len(debt_prods)})")

    # 8. Demographic Target Audience Filter Test
    hnw_prods = db_handler.get_products_by_target_audience("High Net Worth")
    assert len(hnw_prods) > 0
    print(f"\n[7] Target Audience Query ('High Net Worth'): {len(hnw_prods)} matched products across categories.")

    print("\n==========================================================")
    print("  ALL 80 LOAN PRODUCTS & PROFITABILITY TESTS PASSED!      ")
    print("==========================================================\n")


if __name__ == "__main__":
    test_expanded_catalog()
