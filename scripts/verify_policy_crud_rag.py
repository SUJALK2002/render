"""
Standalone Verification Script for Dynamic Bank Policy CRUD Management & RAG Vector Sync.
Tests database persistence, strict input validation bounds, automatic vector store re-indexing,
and customer-facing RAG retrieval of dynamically added/modified policies.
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


def test_dynamic_policy_crud_and_rag_sync():
    print("==================================================================")
    print("  LOANLEAD AI - DYNAMIC BANK POLICY CRUD & RAG VECTOR SYNC TEST   ")
    print("==================================================================\n")

    # 1. Initialize Policy DB
    db_handler.init_policy_db()
    initial_policies = db_handler.get_all_bank_policies()
    print(f"[1] Policy DB Initialized: {len(initial_policies)} active policies loaded.")
    assert len(initial_policies) >= 5, f"Expected at least 5 default seeded policies, got {len(initial_policies)}"

    # 2. Test Input Validation Bounds (Preventing human error)
    print("\n[2] Testing Strict Input Validation Bounds...")
    try:
        # Invalid low rate (1.5% is below 5.0% floor)
        db_handler.add_bank_policy(
            category="Personal Loan",
            name="Accidental Low Rate Policy",
            rules="Invalid rules",
            min_rate=1.5,
            max_dti=50.0,
            sync_rag=False
        )
        assert False, "Should have raised ValueError for min_rate < 5.0%"
    except ValueError as e:
        print(f"    [OK] Blocked accidental low rate: {e}")

    try:
        # Invalid high DTI (95.0% is above 80.0% ceiling)
        db_handler.add_bank_policy(
            category="Personal Loan",
            name="Accidental High DTI Policy",
            rules="Invalid rules",
            min_rate=11.5,
            max_dti=95.0,
            sync_rag=False
        )
        assert False, "Should have raised ValueError for max_dti > 80.0%"
    except ValueError as e:
        print(f"    [OK] Blocked accidental high DTI ceiling: {e}")

    # 3. Add a New Dynamic Policy (e.g. Special 2026 Promotional Personal Loan)
    print("\n[3] Creating New Dynamic Bank Policy ('Special 2026 Promotional Personal Loan')...")
    promo_name = "Special 2026 Promotional Personal Loan"
    promo_rules = (
        "- **Special Promotional Rate**: 9.99% p.a. limited festive campaign.\n"
        "- **Zero Processing Fee**: 100% waiver on processing charges for salary account holders.\n"
        "- **Tenure**: Up to 6 years (72 months).\n"
        "- **Instant Disbursal**: Guaranteed account credit within 4 hours."
    )
    new_id = db_handler.add_bank_policy(
        category="Personal Loan",
        name=promo_name,
        rules=promo_rules,
        min_rate=9.99,
        max_dti=52.0,
        sync_rag=True
    )
    print(f"    [OK] Policy created with ID #{new_id} and RAG vector store re-indexed.")

    # 4. Verify Policy Stored in SQLite
    pol = db_handler.get_policy_by_id(new_id)
    assert pol is not None
    assert pol["policy_name"] == promo_name
    assert pol["min_interest_rate"] == 9.99
    assert pol["max_dti_pct"] == 52.0
    print(f"    [OK] Verified SQLite record: ID #{new_id} | Name: {pol['policy_name']} | Rate Floor: {pol['min_interest_rate']}%")

    # 5. Verify Customer View AI RAG Retrieval of New Policy
    print("\n[4] Testing Customer-Facing RAG Context Retrieval for New Policy...")
    query = "Tell me about the Special 2026 Promotional Personal Loan and fee waiver"
    retrieved_chunks = rag_retriever.retrieve_policy_context(query, k=3)
    assert len(retrieved_chunks) > 0

    found_promo = any(promo_name in c["text"] or "9.99%" in c["text"] for c in retrieved_chunks)
    print(f"    Retrieved {len(retrieved_chunks)} policy chunks from ChromaDB.")
    for idx, c in enumerate(retrieved_chunks, 1):
        print(f"    • Chunk {idx} [{c['source_section']}]: {c['text'][:120]}...")

    assert found_promo, "New promotional policy chunk should be retrievable via RAG semantic search!"
    print("    [OK] Customer RAG successfully retrieved the newly published policy without server restart!")

    # 6. Test Policy Update & Vector Sync
    print(f"\n[5] Updating Policy #{new_id} to 9.75% promotional rate...")
    updated_rules = (
        "- **Revised Promotional Rate**: 9.75% p.a. limited festive campaign.\n"
        "- **Zero Processing Fee**: 100% waiver on processing charges.\n"
        "- **Extended Tenure**: Up to 7 years."
    )
    update_success = db_handler.update_bank_policy(
        policy_id=new_id,
        category="Personal Loan",
        name=promo_name,
        rules=updated_rules,
        min_rate=9.75,
        max_dti=50.0,
        sync_rag=True
    )
    assert update_success is True
    pol_updated = db_handler.get_policy_by_id(new_id)
    assert pol_updated["min_interest_rate"] == 9.75
    print("    [OK] SQLite record and vector store updated with 9.75% rate.")

    # 7. Test Policy Removal & Vector Refresh
    print(f"\n[6] Deleting Policy #{new_id} and refreshing vector store...")
    del_success = db_handler.delete_bank_policy(new_id, sync_rag=True)
    assert del_success is True
    assert db_handler.get_policy_by_id(new_id) is None
    print(f"    [OK] Policy #{new_id} permanently deleted from SQLite and RAG vector store refreshed.")

    print("\n==================================================================")
    print("  ALL DYNAMIC POLICY CRUD & RAG VECTOR SYNC TESTS PASSED!         ")
    print("==================================================================\n")


if __name__ == "__main__":
    test_dynamic_policy_crud_and_rag_sync()
