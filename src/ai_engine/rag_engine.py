"""
RAG Engine Alias Module for LoanLead AI.
Forwards to src.ai_engine.rag_retriever.
"""

from src.ai_engine.rag_retriever import (
    build_index,
    format_context_for_prompt,
    get_chroma_client,
    get_sources_summary,
    retrieve_policy_context,
    sync_policies_to_vectorstore,
)

__all__ = [
    "build_index",
    "format_context_for_prompt",
    "get_chroma_client",
    "get_sources_summary",
    "retrieve_policy_context",
    "sync_policies_to_vectorstore",
]
