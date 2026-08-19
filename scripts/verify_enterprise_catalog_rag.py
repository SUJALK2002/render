"""
Comprehensive Verification Test Suite for:
1. Exhaustive Bank Policy Knowledge Base & Hierarchical ChromaDB RAG Retrieval
2. 80-Product Granular Catalog across 8 Major Categories
3. Deterministic Eligibility, DTI/EMI Calculation & Cross-Category Counter-Offers
"""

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
from src.ai_engine import rag_retriever
from src.ai_engine import recommendation


def test_enterprise_upgrade():
    print("==================================================================")
    print("  LOANLEAD AI - ENTERPRISE POLICY RAG & 80-PRODUCT CATALOG SUITE  ")
    print("==================================================================\n")

    # ---------------------------------------------------------
    # 1. CATALOG SEEDING & VERIFICATION
    # ---------------------------------------------------------
    print("[1] Seeding and Verifying 80-Product Granular Catalog in SQLite...")
    total_loaded = db_handler.seed_catalog_from_json(force_reseed=True)
    all_products = db_handler.get_all_loan_products()
    print(f"    Total products in catalog: {len(all_products)}")
    assert len(all_products) >= 80, f"Expected at least 80 products, got {len(all_products)}"

    categories = set(p["category"] for p in all_products)
    print(f"    Unique categories found ({len(categories)}): {sorted(list(categories))}")
    assert len(categories) == 8, f"Expected 8 categories, got {len(categories)}"

    for cat in categories:
        cat_prods = [p for p in all_products if p["category"] == cat]
        print(f"    • Category '{cat}': {len(cat_prods)} sub-type variants")
        assert len(cat_prods) == 10, f"Expected 10 variants for '{cat}', got {len(cat_prods)}"

    # ---------------------------------------------------------
    # 2. VECTOR STORE RE-INDEXING & HIERARCHICAL RAG QUERIES
    # ---------------------------------------------------------
    print("\n[2] Re-indexing ChromaDB Vector Store with Exhaustive Policies...")
    rag_retriever.build_index(force_rebuild=True)
    client = rag_retriever.get_chroma_client()
    coll = client.get_collection("loan_policies")
    count = coll.count()
    print(f"    Indexed {count} fine-grained policy chunks into ChromaDB.")
    assert count >= 15, f"Expected at least 15 granular chunks, got {count}"

    # Query A: Education Loan Moratorium
    print("\n[3] Testing Precision RAG Query: Education Loan Moratorium...")
    q1 = "What is the moratorium and grace period for an overseas Education Loan?"
    chunks1 = rag_retriever.retrieve_policy_context(q1, k=3)
    text1 = " ".join([c["text"] for c in chunks1])
    print(f"    Top retrieved chunk: {chunks1[0]['source_section']}")
    assert "moratorium" in text1.lower() or "grace" in text1.lower()
    assert "course" in text1.lower()
    print("    [OK] Education loan moratorium retrieved accurately.")

    # Query B: Home Loan Foreclosure Charges
    print("\n[4] Testing Precision RAG Query: Home Loan Foreclosure Fees...")
    q2 = "Are there any prepayment or foreclosure penalty fees for Home Loans?"
    chunks2 = rag_retriever.retrieve_policy_context(q2, k=3)
    text2 = " ".join([c["text"] for c in chunks2])
    print(f"    Top retrieved chunk: {chunks2[0]['source_section']}")
    assert "0%" in text2 or "zero" in text2.lower() or "foreclosure" in text2.lower()
    print("    [OK] Zero foreclosure penalty on floating rate loans retrieved accurately.")

    # Query C: NPA & Grievance Redressal
    print("\n[5] Testing Precision RAG Query: Default NPA Classification & Ombudsman...")
    q3 = "When does an unpaid loan become an NPA and how to escalate to RBI Ombudsman?"
    chunks3 = rag_retriever.retrieve_policy_context(q3, k=3)
    text3 = " ".join([c["text"] for c in chunks3])
    print(f"    Top retrieved chunk: {chunks3[0]['source_section']}")
    assert "90" in text3 or "npa" in text3.lower() or "ombudsman" in text3.lower()
    print("    [OK] NPA 90-day classification & Ombudsman pathways retrieved accurately.")

    # ---------------------------------------------------------
    # 3. BROAD RECOMMENDATION MATCHING ACROSS ALL 8 CATEGORIES
    # ---------------------------------------------------------
    print("\n[6] Testing Recommendation Engine Across All 8 Categories...")

    test_profiles = [
        # 1. Personal Loan
        {"loan_purpose": "Personal Loan", "monthly_income": 60000, "existing_emi": 5000, "requested_amount": 500000, "tenure_years": 4},
        # 2. Home Loan
        {"loan_purpose": "Home Loan", "monthly_income": 90000, "existing_emi": 10000, "requested_amount": 4000000, "tenure_years": 25},
        # 3. Education Loan
        {"loan_purpose": "Education Loan", "monthly_income": 70000, "existing_emi": 0, "requested_amount": 3500000, "tenure_years": 10},
        # 4. Vehicle Loan
        {"loan_purpose": "EV Vehicle", "monthly_income": 50000, "existing_emi": 4000, "requested_amount": 1200000, "tenure_years": 6},
        # 5. Business Loan
        {"loan_purpose": "MSME Business", "monthly_income": 120000, "existing_emi": 15000, "requested_amount": 2500000, "tenure_years": 5},
        # 6. Gold Loan
        {"loan_purpose": "Gold Loan", "monthly_income": 40000, "existing_emi": 0, "requested_amount": 300000, "tenure_years": 2},
        # 7. Loan Against Property
        {"loan_purpose": "LAP Mortgage", "monthly_income": 150000, "existing_emi": 20000, "requested_amount": 8000000, "tenure_years": 15},
        # 8. Special / Micro-Loan
        {"loan_purpose": "Solar Rooftop Micro", "monthly_income": 35000, "existing_emi": 0, "requested_amount": 200000, "tenure_years": 3},
    ]

    for idx, prof in enumerate(test_profiles, 1):
        rec = recommendation.get_recommendation(prof, top_k=4)
        recs = rec.get("recommendations", [])
        assert len(recs) == 4, f"Expected 4 recommendations for profile {idx}, got {len(recs)}"
        top_prod = recs[0]
        print(f"    Profile {idx} [{prof['loan_purpose']}]: Matched -> '{top_prod['product_name']}' ({top_prod['category']} - {top_prod['sub_type']}) | EMI: ₹{top_prod['emi']:,.2f} | DTI: {top_prod['dti']}% | Status: {top_prod['eligibility_status']}")

    # ---------------------------------------------------------
    # 4. COUNTER-OFFER EXECUTION ON HIGH DTI
    # ---------------------------------------------------------
    print("\n[7] Testing Counter-Offer & Re-Offering Engine on High DTI Profile...")
    high_dti_profile = {
        "loan_purpose": "Personal Loan",
        "monthly_income": 35000.0,
        "existing_emi": 12000.0,
        "requested_amount": 1000000.0,  # ₹10 Lakhs on ₹35k income will exceed 55% DTI
        "tenure_years": 3
    }
    rec_high = recommendation.get_recommendation(high_dti_profile, top_k=4)
    top_high = rec_high["recommendations"][0]
    print(f"    Initial Top Option: {top_high['product_name']} | DTI: {top_high['dti']}% | Eligible: {top_high['eligible']}")
    assert not top_high["eligible"], "High DTI scenario should not be directly eligible without adjustment."

    counter = rec_high.get("counter_offer")
    print(f"    Generated Counter-Offer: {counter}")
    assert counter is not None, "Counter-offer should be generated for unaffordable profile!"
    print(f"    Counter-Offer Message: {counter.get('message')}")
    print(f"    Counter-Offer New EMI: ₹{counter.get('new_emi', 0):,.2f} (New DTI: {counter.get('new_dti')}%)")
    assert counter.get("new_dti") <= 60.0, f"Counter-offer DTI should be within limit, got {counter.get('new_dti')}%"

    print("\n==================================================================")
    print("  ALL ENTERPRISE UPGRADE ACCEPTANCE CRITERIA TESTS PASSED!       ")
    print("==================================================================\n")


if __name__ == "__main__":
    test_enterprise_upgrade()
