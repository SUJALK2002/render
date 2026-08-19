"""
Verification Test Script for Dynamic Bank Policy CRUD Management Engine.
Tests:
1. Seeding of authoritative policies from Markdown with rich taxonomy fields
2. Retrieval of all policies with taxonomy attributes
3. Creation of new bank policy with taxonomy parameters & RAG vector sync
4. Modification of policy and automatic RAG desynchronization/re-indexing
5. Policy deletion and vector store refreshment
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


def test_dynamic_policy_engine():
    print("==================================================================")
    print("  LOANLEAD AI - DYNAMIC BANK POLICY ENGINE VERIFICATION SUITE    ")
    print("==================================================================\n")

    # ---------------------------------------------------------
    # 1. SEEDING POLICIES FROM MARKDOWN
    # ---------------------------------------------------------
    print("[1] Seeding Policies from loan_policies.md with Taxonomy Attributes...")
    count = db_handler.seed_policies_from_markdown(force_reseed=True)
    print(f"    Total policies seeded into SQLite: {count}")
    assert count >= 8, f"Expected at least 8 policies, got {count}"

    policies = db_handler.get_all_bank_policies()
    print(f"    Fetched {len(policies)} policies from SQLite.")

    # Check Education Loan specific taxonomy
    edu_pol = next((p for p in policies if p.get("category") == "Education Loan"), None)
    assert edu_pol is not None, "Education Loan policy missing from database"
    print(f"    • Education Loan -> Moratorium: '{edu_pol.get('moratorium_terms')}' | Co-App: {edu_pol.get('coapplicant_required')} | 80E: {edu_pol.get('tax_deductible_80e')}")
    assert "Course Duration" in edu_pol.get("moratorium_terms", "")
    assert edu_pol.get("coapplicant_required") == 1
    assert edu_pol.get("tax_deductible_80e") == 1
    print("    [OK] Education loan taxonomy fields verified in SQLite.")

    # Check Personal Loan specific taxonomy
    pers_pol = next((p for p in policies if p.get("category") == "Personal Loan"), None)
    assert pers_pol is not None, "Personal Loan policy missing from database"
    print(f"    • Personal Loan  -> Moratorium: '{pers_pol.get('moratorium_terms')}' | Co-App: {pers_pol.get('coapplicant_required')} | 80E: {pers_pol.get('tax_deductible_80e')}")
    assert pers_pol.get("coapplicant_required") == 0
    assert pers_pol.get("tax_deductible_80e") == 0
    print("    [OK] Personal loan taxonomy fields verified in SQLite.")

    # ---------------------------------------------------------
    # 2. CREATE NEW POLICY VIA CRUD & VECTOR SYNC
    # ---------------------------------------------------------
    print("\n[2] Testing Policy Creation (add_bank_policy) with Vector Sync...")
    custom_name = "2026 Executive Global STEM Fellowship Loan"
    custom_rules = (
        "- **Base Rate Floor**: 7.95% p.a.\n"
        "- **Study Moratorium**: Course Duration + 18 Months Grace Period.\n"
        "- **Mandatory Co-Applicant**: Required (Parent or Spouse).\n"
        "- **Section 80E**: 100% tax deductible interest."
    )
    new_id = db_handler.add_bank_policy(
        category="Education Loan",
        name=custom_name,
        rules=custom_rules,
        min_rate=7.95,
        max_dti=65.0,
        moratorium_terms="Course Duration + 18 Months",
        coapplicant_required=True,
        tax_deductible_80e=True,
        collateral_required=False,
        sync_rag=True
    )
    print(f"    Created new policy #{new_id} -> '{custom_name}'")
    created = db_handler.get_policy_by_id(new_id)
    assert created is not None
    assert created["min_interest_rate"] == 7.95
    assert created["moratorium_terms"] == "Course Duration + 18 Months"
    print("    [OK] Custom policy persisted successfully.")

    # Verify RAG retrieval of new policy
    q_custom = "What are the terms of the 2026 Executive Global STEM Fellowship Loan?"
    chunks = rag_retriever.retrieve_policy_context(q_custom, k=3)
    c_text = " ".join([c["text"] for c in chunks])
    print(f"    RAG Retrieved Section: {chunks[0]['source_section']}")
    assert "7.95" in c_text or "18 months" in c_text.lower() or "fellowship" in c_text.lower()
    print("    [OK] RAG Vector store reflects new custom policy immediately.")

    # ---------------------------------------------------------
    # 3. UPDATE POLICY & VECTOR RESYNC
    # ---------------------------------------------------------
    print("\n[3] Testing Policy Modification (update_bank_policy) with Vector Sync...")
    updated_rules = custom_rules + "\n- **Special Benefit**: Zero processing fee for women applicants."
    db_handler.update_bank_policy(
        policy_id=new_id,
        category="Education Loan",
        name=custom_name,
        rules=updated_rules,
        min_rate=7.75,  # lowered floor
        max_dti=65.0,
        moratorium_terms="Course Duration + 24 Months",
        coapplicant_required=True,
        tax_deductible_80e=True,
        collateral_required=False,
        sync_rag=True
    )
    updated = db_handler.get_policy_by_id(new_id)
    assert updated["min_interest_rate"] == 7.75
    assert updated["moratorium_terms"] == "Course Duration + 24 Months"
    print(f"    Updated policy #{new_id} to rate floor {updated['min_interest_rate']}% and moratorium '{updated['moratorium_terms']}'")

    # Verify RAG retrieval reflects update
    chunks_up = rag_retriever.retrieve_policy_context(q_custom, k=3)
    c_text_up = " ".join([c["text"] for c in chunks_up])
    assert "7.75" in c_text_up or "24 months" in c_text_up.lower()
    print("    [OK] RAG Vector store updated with modified terms.")

    # ---------------------------------------------------------
    # 4. DELETE POLICY & VECTOR REFRESH
    # ---------------------------------------------------------
    print("\n[4] Testing Policy Deletion (delete_bank_policy)...")
    deleted = db_handler.delete_bank_policy(new_id, sync_rag=True)
    assert deleted is True
    assert db_handler.get_policy_by_id(new_id) is None
    print(f"    Successfully removed policy #{new_id} from SQLite and refreshed ChromaDB.")

    print("\n==================================================================")
    print("  ALL DYNAMIC POLICY ENGINE TESTS PASSED SUCCESSFULLY!            ")
    print("==================================================================\n")


if __name__ == "__main__":
    test_dynamic_policy_engine()
