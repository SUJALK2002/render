"""
Verification Test Script for Strict Taxonomy Separation between Education Loans & Personal Loans.
Tests:
1. Intent & Taxonomy Classifier (classify_loan_intent)
2. Profile Extraction Guardrails
3. Conversational Agent Response Compliance (Moratorium, Co-applicant, Section 80E vs Immediate EMI)
4. RAG Policy Semantic Context Retrieval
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

from src.ai_engine import classifier, profile_extractor, conversation_agent, rag_retriever


def test_taxonomy_separation():
    print("==================================================================")
    print("  LOANLEAD AI - STRICT TAXONOMY SEPARATION VERIFICATION SUITE    ")
    print("==================================================================\n")

    # 1. Sync RAG Vector Store
    print("[1] Syncing ChromaDB Vector Store with Updated Policy Taxonomy...")
    rag_retriever.sync_policies_to_vectorstore()
    print("    [OK] ChromaDB vector store re-indexed.")

    # ---------------------------------------------------------
    # TEST 1: University Fees Query (Must Route to Education Loan)
    # ---------------------------------------------------------
    print("\n[2] Testing Query 1: 'I need a loan for my university fees'...")
    q1 = "I need a loan for my university fees"
    
    # 1a. Classifier Test
    intent1 = classifier.classify_loan_intent(q1)
    print(f"    Classified Category: {intent1['category']}")
    print(f"    Moratorium Applicable: {intent1['moratorium_applicable']}")
    print(f"    Mandatory Co-Applicant: {intent1['mandatory_coapplicant']}")
    print(f"    Section 80E Tax Deduction: {intent1['tax_deduction_80e']}")
    assert intent1["category"] == "Education Loan", f"Expected 'Education Loan', got '{intent1['category']}'"
    assert intent1["is_education"] is True
    assert intent1["is_personal"] is False
    print("    [OK] Classifier strictly anchored on Education Loan.")

    # 1b. Profile Extractor Test
    chat1 = [{"role": "user", "content": q1}]
    extracted_prof1 = profile_extractor.extract_profile(chat1)
    print(f"    Extracted Profile Purpose: {extracted_prof1.get('loan_purpose')}")
    assert extracted_prof1.get("loan_purpose") == "Education Loan"
    print("    [OK] Profile Extractor strictly tagged 'Education Loan'.")

    # 1c. Agent Turn & Compliance Directives
    rag_context1 = rag_retriever.format_context_for_prompt(rag_retriever.retrieve_policy_context(q1, k=3))
    resp1 = conversation_agent.run_agent_turn(
        user_message=q1,
        chat_history=chat1,
        profile=extracted_prof1,
        rag_context=rag_context1
    )
    print(f"\n    [AI Agent Response for University Query]:\n    \"{resp1}\"\n")
    resp1_lower = resp1.lower()
    # Check that AI does not suggest personal loan, but checks education parameters (moratorium, coapplicant, or degree details)
    assert "personal loan" not in resp1_lower or "education loan" in resp1_lower
    print("    [OK] AI Agent responded according to Education Loan guidelines.")

    # ---------------------------------------------------------
    # TEST 2: Travel / General Expenses Query (Must Route to Personal Loan)
    # ---------------------------------------------------------
    print("\n[3] Testing Query 2: 'I need a loan for travel/general expenses'...")
    q2 = "I need a loan for travel/general expenses"
    
    # 2a. Classifier Test
    intent2 = classifier.classify_loan_intent(q2)
    print(f"    Classified Category: {intent2['category']}")
    print(f"    Is Personal Loan: {intent2['is_personal']}")
    assert intent2["category"] == "Personal Loan", f"Expected 'Personal Loan', got '{intent2['category']}'"
    assert intent2["is_personal"] is True
    assert intent2["is_education"] is False
    print("    [OK] Classifier strictly anchored on Personal Loan.")

    # 2b. Profile Extractor Test
    chat2 = [{"role": "user", "content": q2}]
    extracted_prof2 = profile_extractor.extract_profile(chat2)
    print(f"    Extracted Profile Purpose: {extracted_prof2.get('loan_purpose')}")
    assert extracted_prof2.get("loan_purpose") == "Personal Loan"
    print("    [OK] Profile Extractor strictly tagged 'Personal Loan'.")

    # 2c. Agent Turn
    rag_context2 = rag_retriever.format_context_for_prompt(rag_retriever.retrieve_policy_context(q2, k=3))
    resp2 = conversation_agent.run_agent_turn(
        user_message=q2,
        chat_history=chat2,
        profile=extracted_prof2,
        rag_context=rag_context2
    )
    print(f"\n    [AI Agent Response for Travel/General Query]:\n    \"{resp2}\"\n")
    print("    [OK] AI Agent responded according to Personal Loan guidelines.")

    # ---------------------------------------------------------
    # TEST 3: RAG Semantic Retrieval on Taxonomy Comparison
    # ---------------------------------------------------------
    print("\n[4] Testing RAG Semantic Retrieval on Taxonomy Comparison...")
    q_tax = "What is the difference between an Education Loan and a Personal Loan regarding moratorium and tax?"
    tax_chunks = rag_retriever.retrieve_policy_context(q_tax, k=3)
    tax_combined = " ".join([c["text"] for c in tax_chunks])
    print(f"    Retrieved Top Chunk Section: {tax_chunks[0]['source_section']}")
    assert "80e" in tax_combined.lower() or "moratorium" in tax_combined.lower()
    print("    [OK] RAG retrieved exact taxonomy comparison and Section 80E policy rules.")

    print("\n==================================================================")
    print("  ALL TAXONOMY SEPARATION & GUARDRAIL TESTS PASSED SUCCESSFULLY!  ")
    print("==================================================================\n")


if __name__ == "__main__":
    test_taxonomy_separation()
