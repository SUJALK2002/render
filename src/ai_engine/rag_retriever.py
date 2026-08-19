"""
RAG Policy Retriever Module for LoanLead AI.

Indexes bank policies into ChromaDB / FAISS and retrieves relevant chunks for customer queries.
Synchronizes dynamically whenever administrators create, update, or delete bank policies in SQLite.
Feeds into conversation_agent.py (Advise stage) and app.py (Sources UI expander).
"""

import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.api import ClientAPI

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import CHROMA_PERSIST_DIR

logger = logging.getLogger(__name__)

COLLECTION_NAME = "loan_policies"
DEFAULT_POLICIES_PATH = project_root / "data" / "raw" / "loan_policies.md"

_chroma_client: Optional[ClientAPI] = None


def get_chroma_client(persist_dir: Optional[str] = None) -> ClientAPI:
    """
    Returns a singleton PersistentClient instance pointing to CHROMA_PERSIST_DIR.
    """
    global _chroma_client
    target_dir = persist_dir or CHROMA_PERSIST_DIR
    os.makedirs(target_dir, exist_ok=True)
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=target_dir)
    return _chroma_client


def _parse_policy_chunks_from_db() -> List[Dict[str, str]]:
    """
    Parses active bank policies directly from SQLite bank_policies table into RAG document chunks.
    Splits sub-headings (###) and granular clauses for maximum semantic precision.
    """
    try:
        from src.database import db_handler
        policies = db_handler.get_all_bank_policies()
        if not policies:
            return []

        chunks: List[Dict[str, str]] = []
        for pol in policies:
            category = pol.get("category", "General")
            name = pol.get("policy_name", "Bank Policy")
            rules = pol.get("rules_markdown", "").strip()
            min_rate = pol.get("min_interest_rate", 0.0)
            max_dti = pol.get("max_dti_pct", 0.0)
            mora = pol.get("moratorium_terms", "None")
            coapp = "Yes (Mandatory)" if pol.get("coapplicant_required") else "No (Single Applicant)"
            tax80e = "Yes (100% Interest Deductible under Section 80E)" if pol.get("tax_deductible_80e") else "No"
            collat = "Yes (Secured Asset/Property)" if pol.get("collateral_required") else "No (100% Unsecured)"

            taxonomy_header = (
                f"Bank Policy: {name} (Category: {category})\n"
                f"- Minimum Rate Floor: {min_rate}% p.a.\n"
                f"- Maximum Regulatory DTI Limit: {max_dti}%\n"
                f"- Moratorium Terms: {mora}\n"
                f"- Co-Applicant Requirement: {coapp}\n"
                f"- Section 80E Tax Deduction: {tax80e}\n"
                f"- Collateral Security: {collat}\n"
            )

            # If the rules contain sub-headings (###), split into granular sub-chunks
            if "###" in rules:
                sub_sections = re.split(r'\n(?=###\s+)', rules)
                for sub in sub_sections:
                    sub = sub.strip()
                    if not sub:
                        continue
                    sub_lines = sub.split("\n")
                    sub_heading = sub_lines[0].replace("###", "").strip()
                    sub_body = "\n".join(sub_lines[1:]).strip() if len(sub_lines) > 1 else sub

                    chunk_text = (
                        f"{taxonomy_header}"
                        f"Section: {sub_heading}\n\n"
                        f"{sub_body}"
                    )
                    chunks.append({
                        "text":           chunk_text,
                        "source_section": f"{category} - {name} ({sub_heading})",
                        "loan_category":  category,
                    })
            else:
                chunk_text = (
                    f"{taxonomy_header}\n"
                    f"Guidelines & Rules:\n{rules}"
                )
                chunks.append({
                    "text":           chunk_text,
                    "source_section": f"{category} - {name}",
                    "loan_category":  category,
                })
        return chunks
    except Exception as e:
        logger.warning("Could not fetch policy chunks from SQLite: %s", e)
        return []


def _parse_policy_chunks(file_path: Path) -> List[Dict[str, str]]:
    """
    Parses loan_policies.md into self-contained hierarchical chunks by '##' and '###' boundaries.
    Ensures exact policy rules, moratorium clauses, foreclosure fees, DTI formulas,
    and grievance pathways are indexable with citation headers.
    """
    if not file_path.exists():
        logger.error("Loan policies file not found at: %s", file_path)
        return []

    text = file_path.read_text(encoding="utf-8")
    # Split by Level 2 sections (##)
    sections = re.split(r'\n(?=##\s+)', text)
    chunks: List[Dict[str, str]] = []

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split("\n")
        heading_line = lines[0].replace("##", "").replace("#", "").strip()
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

        if not heading_line:
            continue

        # If section contains sub-headings (###), split into granular sub-chunks
        if "###" in body:
            sub_sections = re.split(r'\n(?=###\s+)', body)
            for sub in sub_sections:
                sub = sub.strip()
                if not sub:
                    continue
                sub_lines = sub.split("\n")
                sub_title = sub_lines[0].replace("###", "").strip()
                sub_content = "\n".join(sub_lines[1:]).strip() if len(sub_lines) > 1 else sub

                chunks.append({
                    "text": f"Bank Policy - {heading_line} -> {sub_title}:\n{sub_content}",
                    "source_section": f"{heading_line} - {sub_title}"
                })
        else:
            chunks.append({
                "text": f"Bank Policy - {heading_line}:\n{body}",
                "source_section": heading_line
            })

    return chunks


def build_index(force_rebuild: bool = False, policies_path: Optional[str] = None) -> None:
    """
    Indexes policy documents into the ChromaDB collection.
    Prioritizes active SQLite bank_policies table, falling back to data/raw/loan_policies.md.
    """
    client = get_chroma_client()
    target_path = Path(policies_path) if policies_path else DEFAULT_POLICIES_PATH

    try:
        existing_collections = [c.name for c in client.list_collections()]
        if COLLECTION_NAME in existing_collections:
            collection = client.get_collection(COLLECTION_NAME)
            count = collection.count()
            if count > 0 and not force_rebuild:
                logger.info(
                    "ChromaDB collection '%s' already indexed with %d chunks. Skipping rebuild.",
                    COLLECTION_NAME,
                    count
                )
                return
            if force_rebuild:
                logger.info("Force rebuild requested. Deleting existing '%s' collection.", COLLECTION_NAME)
                client.delete_collection(COLLECTION_NAME)

        collection = client.create_collection(name=COLLECTION_NAME)

        # 1. Parse policy chunks from loan_policies.md (hierarchical ## and ###)
        chunks = _parse_policy_chunks(target_path)

        # 2. Augment with active SQLite dynamic bank_policies records
        db_chunks = _parse_policy_chunks_from_db()
        for dbc in db_chunks:
            if not any(dbc["text"] == c["text"] for c in chunks):
                chunks.append(dbc)

        if not chunks:
            logger.warning("No policy chunks found to index into vector store.")
            return

        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source_section": c["source_section"],
                "loan_category":  c.get("loan_category", "General"),
            }
            for c in chunks
        ]
        ids = [f"policy_chunk_{i+1:03d}" for i in range(len(chunks))]

        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        logger.info("Successfully indexed %d policy chunks into ChromaDB '%s'.", len(chunks), COLLECTION_NAME)

    except Exception as e:
        logger.error("Failed to build ChromaDB policy index: %s", e)
        raise


def sync_policies_to_vectorstore() -> int:
    """
    Desynchronizes/refreshes and re-indexes the RAG vector store whenever bank policies
    are created, updated, or deleted by administrators.
    Returns the total number of chunks indexed.
    """
    try:
        build_index(force_rebuild=True)
        client = get_chroma_client()
        coll = client.get_collection(COLLECTION_NAME)
        count = coll.count()
        logger.info("Synced %d policy chunks to vector store.", count)
        return count
    except Exception as e:
        logger.error("Failed to sync policies to vector store: %s", e)
        return 0


def retrieve_policy_context(
    query: str,
    k: int = 3,
    loan_category: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Retrieves the top-k most relevant policy chunks for a given query from ChromaDB.

    When ``loan_category`` is provided (e.g. "Home Loan"), the query is first
    executed with a ChromaDB metadata filter on the ``loan_category`` field so
    that only same-category policy chunks are returned.  If the filtered query
    returns zero results, the filter is silently dropped and the full collection
    is queried as a fallback.

    Results are deduplicated by ``source_section`` (the proxy for
    ``(document_id, section_id)``) so the same policy clause never appears
    twice in the context block.

    Returns
    -------
    List of dicts: [{'text': '...', 'source_section': '...'}]
    """
    if not query or not query.strip():
        return []

    try:
        client = get_chroma_client()
        existing_collections = [c.name for c in client.list_collections()]
        if COLLECTION_NAME not in existing_collections:
            build_index()

        collection = client.get_collection(COLLECTION_NAME)
        if collection.count() == 0:
            build_index(force_rebuild=True)

        n_results = min(k, collection.count())

        def _run_query(where_filter=None):
            kwargs = {"query_texts": [query.strip()], "n_results": n_results}
            if where_filter:
                kwargs["where"] = where_filter
            return collection.query(**kwargs)

        # ── Attempt filtered query first ───────────────────────────────────────────
        results = None
        if loan_category:
            try:
                results = _run_query(where_filter={"loan_category": loan_category})
                # Check if filter returned useful docs
                if not (results and results.get("documents") and results["documents"][0]):
                    logger.debug(
                        "RAG: loan_category filter '%s' returned 0 results; falling back to unfiltered.",
                        loan_category,
                    )
                    results = None
            except Exception as filter_err:
                logger.debug("RAG metadata filter error (falling back): %s", filter_err)
                results = None

        # ── Fallback: unfiltered query ────────────────────────────────────────────────
        if results is None:
            results = _run_query()

        # ── Build result list with source_section deduplication ──────────────────────
        retrieved: List[Dict[str, str]] = []
        seen_sections: set = set()

        if results and results.get("documents") and results["documents"][0]:
            docs  = results["documents"][0]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)

            for doc_text, meta in zip(docs, metas):
                section = meta.get("source_section", "General Policies") if meta else "General Policies"
                # Deduplicate by source_section (proxy for document_id + section_id)
                if section in seen_sections:
                    continue
                seen_sections.add(section)
                retrieved.append({"text": doc_text, "source_section": section})

        return retrieved

    except Exception as e:
        logger.error("Error during policy context retrieval: %s", e)
        return []


def format_context_for_prompt(results: List[Dict[str, str]]) -> str:
    """
    Formats a list of retrieved chunk dicts into an LLM-ready context block.
    If results is empty, returns an explicit notice to prevent general hallucination.
    """
    if not results:
        return "No specific policy information found for this question."

    formatted_chunks = []
    for r in results:
        section = r.get("source_section", "Bank Policy")
        text = r.get("text", "").strip()
        formatted_chunks.append(f"[Source: {section}]\n{text}")

    return "\n\n".join(formatted_chunks)


def get_sources_summary(results: List[Dict[str, str]]) -> List[str]:
    """
    Returns an ordered, deduplicated list of source section names from retrieval results.
    """
    if not results:
        return []

    seen = set()
    sources = []
    for r in results:
        sec = r.get("source_section", "General")
        if sec and sec not in seen:
            seen.add(sec)
            sources.append(sec)

    return sources
