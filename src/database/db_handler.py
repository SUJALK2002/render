"""
SQLite Database Handler for LoanLead AI.
Single source of truth for all SQLite database operations:
users, leads, loan_products, bank_policies, and conversation turns.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Dict, Generator, List, Optional
import uuid

# Add project root to sys.path if executed directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import DB_PATH

logger = logging.getLogger(__name__)


class DBError(Exception):
    """Custom exception for database operations in LoanLead AI."""
    pass


def _ensure_db_dir(db_path: str) -> None:
    """Ensure the directory for the database file exists."""
    dir_name = os.path.dirname(db_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)


@contextmanager
def get_db_connection(db_path: Optional[str] = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager for database connections.
    Ensures safe opening, setting row factory, and deterministic closing.
    """
    target_path = db_path or DB_PATH
    _ensure_db_dir(target_path)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _trigger_vectorstore_sync() -> None:
    """
    Helper to trigger vector store re-indexing when policies are modified.
    Avoids circular import by importing lazily.
    """
    try:
        from src.ai_engine.rag_retriever import sync_policies_to_vectorstore
        sync_policies_to_vectorstore()
    except Exception as e:
        logger.warning("Could not sync policies to vector store automatically: %s", e)


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initializes the database schema if tables do not exist.
    Creates tables: users, leads, loan_products, bank_policies, conversations.
    """
    create_users_table = """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT UNIQUE NOT NULL,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'customer',
        full_name TEXT,
        email TEXT,
        phone TEXT,
        created_at TEXT
    );
    """

    create_leads_table = """
    CREATE TABLE IF NOT EXISTS leads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        reference_id TEXT UNIQUE NOT NULL,
        user_id TEXT,
        name TEXT,
        phone TEXT,
        email TEXT,
        employment_type TEXT,
        monthly_income REAL,
        existing_emi REAL,
        loan_purpose TEXT,
        requested_amount REAL,
        tenure_years INTEGER,
        preferences TEXT,
        recommended_product TEXT,
        recommended_rate REAL,
        estimated_emi REAL,
        dti_percent REAL,
        eligibility_status TEXT,
        lead_score TEXT,
        status TEXT DEFAULT 'New',
        created_at TEXT
    );
    """

    create_loan_products_table = """
    CREATE TABLE IF NOT EXISTS loan_products (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        product_id TEXT UNIQUE,
        product_name TEXT UNIQUE NOT NULL,
        category TEXT NOT NULL,
        sub_type TEXT,
        sub_type_name TEXT,
        target_audience TEXT,
        min_amount REAL DEFAULT 0.0,
        max_amount REAL DEFAULT 0.0,
        interest_rate REAL,
        min_rate REAL,
        max_rate REAL,
        rate_type TEXT DEFAULT 'Fixed',
        max_tenure_years INTEGER,
        max_tenure_months INTEGER,
        min_income REAL,
        processing_fee_pct REAL DEFAULT 0.5,
        min_credit_score INTEGER DEFAULT 650,
        max_dti_limit REAL DEFAULT 55.0,
        moratorium_allowed INTEGER DEFAULT 0,
        moratorium_details TEXT,
        collateral_required INTEGER DEFAULT 0,
        bank_margin_percent REAL,
        flexibility_score INTEGER DEFAULT 5,
        features_summary TEXT
    );
    """

    create_bank_policies_table = """
    CREATE TABLE IF NOT EXISTS bank_policies (
        policy_id INTEGER PRIMARY KEY AUTOINCREMENT,
        category TEXT NOT NULL,
        policy_name TEXT NOT NULL,
        rules_markdown TEXT NOT NULL,
        min_interest_rate REAL,
        max_dti_pct REAL,
        moratorium_terms TEXT DEFAULT 'None',
        coapplicant_required INTEGER DEFAULT 0,
        tax_deductible_80e INTEGER DEFAULT 0,
        collateral_required INTEGER DEFAULT 0,
        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """

    create_conversations_table = """
    CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        lead_reference_id TEXT,
        user_id TEXT,
        role TEXT,
        message TEXT,
        stage TEXT,
        timestamp TEXT
    );
    """

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(create_users_table)
            cursor.execute(create_leads_table)
            cursor.execute(create_loan_products_table)
            cursor.execute(create_bank_policies_table)
            cursor.execute(create_conversations_table)

            # Migrate missing columns if running on pre-existing database
            try:
                cursor.execute("ALTER TABLE users ADD COLUMN phone TEXT;")
            except sqlite3.OperationalError:
                pass

            try:
                cursor.execute("ALTER TABLE leads ADD COLUMN user_id TEXT;")
            except sqlite3.OperationalError:
                pass

            try:
                cursor.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT;")
            except sqlite3.OperationalError:
                pass

            # Migrate policy taxonomy columns
            for pol_col in [
                "moratorium_terms TEXT DEFAULT 'None'",
                "coapplicant_required INTEGER DEFAULT 0",
                "tax_deductible_80e INTEGER DEFAULT 0",
                "collateral_required INTEGER DEFAULT 0"
            ]:
                try:
                    cursor.execute(f"ALTER TABLE bank_policies ADD COLUMN {pol_col};")
                except sqlite3.OperationalError:
                    pass

            # Ensure all rich catalog columns exist
            for col_def in [
                "product_id TEXT",
                "sub_type TEXT",
                "sub_type_name TEXT",
                "target_audience TEXT",
                "min_amount REAL DEFAULT 0.0",
                "max_amount REAL DEFAULT 0.0",
                "min_rate REAL",
                "max_rate REAL",
                "rate_type TEXT DEFAULT 'Fixed'",
                "max_tenure_months INTEGER",
                "processing_fee_pct REAL DEFAULT 0.5",
                "min_credit_score INTEGER DEFAULT 650",
                "max_dti_limit REAL DEFAULT 55.0",
                "moratorium_allowed INTEGER DEFAULT 0",
                "moratorium_details TEXT",
                "collateral_required INTEGER DEFAULT 0",
                "bank_margin_percent REAL",
                "flexibility_score INTEGER DEFAULT 5",
                "features_summary TEXT"
            ]:
                try:
                    cursor.execute(f"ALTER TABLE loan_products ADD COLUMN {col_def};")
                except sqlite3.OperationalError:
                    pass

            conn.commit()

        # Seed default policies if table is empty
        _seed_default_policies_if_empty(db_path)

    except sqlite3.Error as e:
        raise DBError(f"Failed to initialize database schema: {e}") from e


def _seed_default_policies_if_empty(db_path: Optional[str] = None) -> None:
    """
    Seeds initial bank policies from data/raw/loan_policies.md if bank_policies table is empty.
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS cnt FROM bank_policies;")
            row = cursor.fetchone()
            if row and row["cnt"] > 0:
                return

        seed_policies_from_markdown(force_reseed=False, db_path=db_path)
    except Exception as e:
        logger.warning("Could not auto-seed default bank policies: %s", e)


def seed_policies_from_markdown(
    md_path: Optional[str] = None,
    force_reseed: bool = False,
    db_path: Optional[str] = None
) -> int:
    """
    Parses data/raw/loan_policies.md and populates/refreshes the bank_policies table in SQLite.
    Returns the total number of policies seeded.
    """
    init_db(db_path)
    policies_path = Path(md_path) if md_path else project_root / "data" / "raw" / "loan_policies.md"
    if not policies_path.exists():
        logger.warning("Policy markdown manual not found at: %s", policies_path)
        return 0

    try:
        text = policies_path.read_text(encoding="utf-8")
        sections = re.split(r'\n(?=##\s+)', text)

        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            if force_reseed:
                cursor.execute("DELETE FROM bank_policies;")
                conn.commit()

            count = 0
            for sec in sections:
                sec = sec.strip()
                if not sec:
                    continue
                lines = sec.split("\n")
                heading = lines[0].replace("##", "").replace("#", "").strip()
                body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

                if not heading:
                    continue

                # Category & Taxonomy Rules
                category = "General Policy"
                moratorium = "None"
                coapplicant = 0
                tax_80e = 0
                collateral = 0
                min_rate = 8.15
                max_dti = 55.0

                if "Personal" in heading and "Education" not in heading:
                    category = "Personal Loan"
                    min_rate = 10.5
                    max_dti = 55.0
                    moratorium = "None (Immediate monthly EMIs)"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 0
                elif "Education" in heading and "Personal" not in heading:
                    category = "Education Loan"
                    min_rate = 8.45
                    max_dti = 60.0
                    moratorium = "Course Duration + 12 Months Grace Period"
                    coapplicant = 1
                    tax_80e = 1
                    collateral = 0
                elif "Taxonomy" in heading or ("Education" in heading and "Personal" in heading):
                    category = "Taxonomy & Governance"
                    min_rate = 8.45
                    max_dti = 60.0
                    moratorium = "Education: Course + 12m | Personal: None"
                    coapplicant = 1
                    tax_80e = 1
                    collateral = 0
                elif "Home" in heading:
                    category = "Home Loan"
                    min_rate = 8.15
                    max_dti = 60.0
                    moratorium = "12-18 Months (Construction Only)"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 1
                elif "Vehicle" in heading or "EV" in heading:
                    category = "Vehicle Loan"
                    min_rate = 8.65
                    max_dti = 55.0
                    moratorium = "None"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 1
                elif "Business" in heading or "MSME" in heading:
                    category = "Business Loan"
                    min_rate = 9.25
                    max_dti = 50.0
                    moratorium = "6-12 Months (Machinery / Plant Setup)"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 0
                elif "Gold" in heading:
                    category = "Gold Loan"
                    min_rate = 7.5
                    max_dti = 75.0
                    moratorium = "Bullet Repayment Option"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 1
                elif "Property" in heading or "LAP" in heading:
                    category = "Loan Against Property"
                    min_rate = 8.75
                    max_dti = 60.0
                    moratorium = "None"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 1
                elif "Special" in heading or "Micro" in heading:
                    category = "Special / Micro-Loan"
                    min_rate = 7.0
                    max_dti = 60.0
                    moratorium = "Seasonal / Disaster Grace"
                    coapplicant = 0
                    tax_80e = 0
                    collateral = 0
                elif "Prepayment" in heading or "Foreclosure" in heading or "Fee" in heading:
                    category = "Fee Schedule"
                elif "Grievance" in heading or "Dispute" in heading or "NPA" in heading:
                    category = "Compliance & Governance"
                elif "Eligibility" in heading or "Risk" in heading:
                    category = "Risk & Eligibility"

                cursor.execute(
                    """
                    INSERT INTO bank_policies (
                        category, policy_name, rules_markdown, min_interest_rate, max_dti_pct,
                        moratorium_terms, coapplicant_required, tax_deductible_80e, collateral_required,
                        last_updated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        category, heading, body, min_rate, max_dti,
                        moratorium, coapplicant, tax_80e, collateral,
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    )
                )
                count += 1
            conn.commit()

        logger.info("Successfully seeded %d bank policies into SQLite from loan_policies.md.", count)
        _trigger_vectorstore_sync()
        return count
    except Exception as e:
        logger.error("Failed to seed policies from Markdown: %s", e)
        return 0


# --- Policy CRUD Operations (Dynamic Bank Policy Engine) ---

def init_policy_db(db_path: Optional[str] = None) -> None:
    """Explicit initializer for policy tables and seed data."""
    init_db(db_path)


def add_bank_policy(
    category: str,
    name: str,
    rules: str,
    min_rate: float,
    max_dti: float,
    moratorium_terms: str = "None",
    coapplicant_required: bool = False,
    tax_deductible_80e: bool = False,
    collateral_required: bool = False,
    sync_rag: bool = True,
    db_path: Optional[str] = None
) -> int:
    """
    Inserts a new bank policy with strict input validation bounds and taxonomy metadata.
    Automatically synchronizes the RAG vector store.
    """
    init_db(db_path)

    # Input validation bounds
    if not category or not category.strip():
        raise ValueError("Policy category cannot be empty.")
    if not name or not name.strip():
        raise ValueError("Policy title cannot be empty.")
    if not rules or not rules.strip():
        raise ValueError("Policy rules markdown cannot be empty.")

    min_rate = float(min_rate)
    max_dti = float(max_dti)

    if not (5.0 <= min_rate <= 35.0):
        raise ValueError(f"Interest rate floor {min_rate}% must be between 5.0% and 35.0%.")
    if not (20.0 <= max_dti <= 80.0):
        raise ValueError(f"Max DTI limit {max_dti}% must be between 20.0% and 80.0%.")

    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    sql = """
    INSERT INTO bank_policies (
        category, policy_name, rules_markdown, min_interest_rate, max_dti_pct,
        moratorium_terms, coapplicant_required, tax_deductible_80e, collateral_required,
        last_updated
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (
                category.strip(),
                name.strip(),
                rules.strip(),
                min_rate,
                max_dti,
                str(moratorium_terms or "None").strip(),
                1 if coapplicant_required else 0,
                1 if tax_deductible_80e else 0,
                1 if collateral_required else 0,
                updated_at
            ))
            conn.commit()
            policy_id = cursor.lastrowid

        if sync_rag:
            _trigger_vectorstore_sync()

        return policy_id
    except sqlite3.Error as e:
        raise DBError(f"Failed to add bank policy '{name}': {e}") from e


def get_all_bank_policies(
    category: Optional[str] = None,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieves all bank policies from SQLite ordered by last_updated DESC.
    """
    init_db(db_path)
    if category:
        sql = "SELECT * FROM bank_policies WHERE LOWER(category) = LOWER(?) ORDER BY policy_id DESC;"
        params = (category.strip(),)
    else:
        sql = "SELECT * FROM bank_policies ORDER BY policy_id DESC;"
        params = ()

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch bank policies: {e}") from e


def get_policy_by_id(policy_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves a single bank policy record by its policy_id.
    """
    init_db(db_path)
    sql = "SELECT * FROM bank_policies WHERE policy_id = ?;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (int(policy_id),))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch policy id {policy_id}: {e}") from e


def update_bank_policy(
    policy_id: int,
    category: str,
    name: str,
    rules: str,
    min_rate: float,
    max_dti: float,
    moratorium_terms: str = "None",
    coapplicant_required: bool = False,
    tax_deductible_80e: bool = False,
    collateral_required: bool = False,
    sync_rag: bool = True,
    db_path: Optional[str] = None
) -> bool:
    """
    Updates an existing bank policy with validation checks and taxonomy attributes.
    """
    init_db(db_path)

    if not category or not category.strip():
        raise ValueError("Policy category cannot be empty.")
    if not name or not name.strip():
        raise ValueError("Policy title cannot be empty.")
    if not rules or not rules.strip():
        raise ValueError("Policy rules markdown cannot be empty.")

    min_rate = float(min_rate)
    max_dti = float(max_dti)

    if not (5.0 <= min_rate <= 35.0):
        raise ValueError(f"Interest rate floor {min_rate}% must be between 5.0% and 35.0%.")
    if not (20.0 <= max_dti <= 80.0):
        raise ValueError(f"Max DTI limit {max_dti}% must be between 20.0% and 80.0%.")

    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    sql = """
    UPDATE bank_policies
    SET category = ?, policy_name = ?, rules_markdown = ?, min_interest_rate = ?, max_dti_pct = ?,
        moratorium_terms = ?, coapplicant_required = ?, tax_deductible_80e = ?, collateral_required = ?,
        last_updated = ?
    WHERE policy_id = ?;
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (
                category.strip(),
                name.strip(),
                rules.strip(),
                min_rate,
                max_dti,
                str(moratorium_terms or "None").strip(),
                1 if coapplicant_required else 0,
                1 if tax_deductible_80e else 0,
                1 if collateral_required else 0,
                updated_at,
                int(policy_id)
            ))
            conn.commit()
            updated = cursor.rowcount > 0

        if updated and sync_rag:
            _trigger_vectorstore_sync()

        return updated
    except sqlite3.Error as e:
        raise DBError(f"Failed to update bank policy id {policy_id}: {e}") from e


def delete_bank_policy(
    policy_id: int,
    sync_rag: bool = True,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a bank policy from SQLite and triggers RAG sync.
    """
    init_db(db_path)
    sql = "DELETE FROM bank_policies WHERE policy_id = ?;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (int(policy_id),))
            conn.commit()
            deleted = cursor.rowcount > 0

        if deleted and sync_rag:
            _trigger_vectorstore_sync()

        return deleted
    except sqlite3.Error as e:
        raise DBError(f"Failed to delete bank policy id {policy_id}: {e}") from e


# --- User Management Operations ---

def create_user(
    username: str,
    password_hash: str,
    role: str = "customer",
    full_name: str = "",
    email: str = "",
    phone: str = "",
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Creates a new user record in the users table.
    """
    init_db(db_path)
    user_id = f"USR-{uuid.uuid4().hex[:8].upper()}" if role == "customer" else f"ADM-{uuid.uuid4().hex[:6].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO users (user_id, username, password_hash, role, full_name, email, phone, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (
                user_id,
                username.strip().lower(),
                password_hash,
                role.strip().lower(),
                full_name.strip(),
                email.strip().lower(),
                phone.strip(),
                created_at
            ))
            conn.commit()
            return {
                "user_id": user_id,
                "username": username.strip().lower(),
                "role": role.strip().lower(),
                "full_name": full_name.strip(),
                "email": email.strip().lower(),
                "phone": phone.strip(),
                "created_at": created_at
            }
    except sqlite3.Error as e:
        raise DBError(f"Failed to create user '{username}': {e}") from e


def get_user_by_username(username: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves user record by username.
    """
    init_db(db_path)
    clean = username.strip().lower()
    if not clean:
        return None
    sql = "SELECT * FROM users WHERE LOWER(username) = LOWER(?);"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (clean,))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch user '{username}': {e}") from e


def get_user_by_email(email: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves user record by email.
    """
    init_db(db_path)
    clean = email.strip().lower()
    if not clean:
        return None
    sql = "SELECT * FROM users WHERE LOWER(email) = LOWER(?);"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (clean,))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch user with email '{email}': {e}") from e


def get_user_by_phone(phone: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves user record by phone.
    """
    init_db(db_path)
    clean = phone.strip()
    if not clean:
        return None
    sql = "SELECT * FROM users WHERE phone = ?;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (clean,))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch user with phone '{phone}': {e}") from e


def get_user_by_identifier(identifier: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves user record by username OR email.
    """
    init_db(db_path)
    clean = identifier.strip().lower()
    if not clean:
        return None
    sql = "SELECT * FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?);"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (clean, clean))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch user by identifier '{identifier}': {e}") from e


def get_user_by_id(user_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieves user record by user_id.
    """
    init_db(db_path)
    sql = "SELECT * FROM users WHERE user_id = ?;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch user by id '{user_id}': {e}") from e


# --- Catalog Operations ---

def insert_loan_product(product: Dict[str, Any], db_path: Optional[str] = None) -> None:
    """
    Inserts or updates a loan product catalog entry with complete metadata.
    """
    init_db(db_path)
    sql = """
    INSERT INTO loan_products (
        product_id, product_name, category, sub_type, sub_type_name, target_audience,
        min_amount, max_amount, interest_rate, min_rate, max_rate, rate_type,
        max_tenure_years, max_tenure_months, min_income, processing_fee_pct,
        min_credit_score, max_dti_limit, moratorium_allowed, moratorium_details,
        collateral_required, bank_margin_percent, flexibility_score, features_summary
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(product_name) DO UPDATE SET
        product_id = excluded.product_id,
        category = excluded.category,
        sub_type = excluded.sub_type,
        sub_type_name = excluded.sub_type_name,
        target_audience = excluded.target_audience,
        min_amount = excluded.min_amount,
        max_amount = excluded.max_amount,
        interest_rate = excluded.interest_rate,
        min_rate = excluded.min_rate,
        max_rate = excluded.max_rate,
        rate_type = excluded.rate_type,
        max_tenure_years = excluded.max_tenure_years,
        max_tenure_months = excluded.max_tenure_months,
        min_income = excluded.min_income,
        processing_fee_pct = excluded.processing_fee_pct,
        min_credit_score = excluded.min_credit_score,
        max_dti_limit = excluded.max_dti_limit,
        moratorium_allowed = excluded.moratorium_allowed,
        moratorium_details = excluded.moratorium_details,
        collateral_required = excluded.collateral_required,
        bank_margin_percent = excluded.bank_margin_percent,
        flexibility_score = excluded.flexibility_score,
        features_summary = excluded.features_summary;
    """
    p_id = product.get("product_id") or f"PRD-{uuid.uuid4().hex[:6].upper()}"
    p_name = product.get("product_name")
    category = product.get("category")
    sub_type = product.get("sub_type") or product.get("sub_type_name") or category
    sub_type_name = product.get("sub_type_name") or sub_type
    target_audience = product.get("target_audience") or "General"
    min_amount = float(product.get("min_amount", 0.0))
    max_amount = float(product.get("max_amount", 0.0))
    nominal_rate = float(product.get("interest_rate", 0.0))

    rate_range = product.get("interest_rate_range", {})
    if isinstance(rate_range, dict):
        min_rate = float(rate_range.get("min_rate", nominal_rate))
        max_rate = float(rate_range.get("max_rate", nominal_rate))
        rate_type = str(rate_range.get("rate_type", "Fixed"))
    else:
        min_rate = nominal_rate
        max_rate = nominal_rate
        rate_type = "Fixed"

    max_tenure_years = int(product.get("max_tenure_years", 0))
    max_tenure_months = int(product.get("max_tenure_months", max_tenure_years * 12))
    if max_tenure_years == 0 and max_tenure_months > 0:
        max_tenure_years = max(1, max_tenure_months // 12)

    min_income = float(product.get("min_income", 0.0))
    proc_fee = float(product.get("processing_fee_pct", 0.5))
    min_cibil = int(product.get("min_credit_score", 650))
    max_dti = float(product.get("max_dti_limit", 55.0))
    mora_allowed = 1 if product.get("moratorium_allowed") else 0
    mora_details = str(product.get("moratorium_details", ""))
    collateral = 1 if product.get("collateral_required") else 0
    bank_margin = float(product.get("bank_margin_percent", 2.0))
    flex_score = int(product.get("flexibility_score", 5))

    features = product.get("features_summary", [])
    features_json = json.dumps(features) if isinstance(features, (list, dict)) else str(features)

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (
                p_id, p_name, category, sub_type, sub_type_name, target_audience,
                min_amount, max_amount, nominal_rate, min_rate, max_rate, rate_type,
                max_tenure_years, max_tenure_months, min_income, proc_fee,
                min_cibil, max_dti, mora_allowed, mora_details,
                collateral, bank_margin, flex_score, features_json
            ))
            conn.commit()
    except sqlite3.Error as e:
        raise DBError(f"Failed to insert loan product '{product.get('product_name')}': {e}") from e


def seed_catalog_from_json(
    json_path: Optional[str] = None,
    force_reseed: bool = False,
    db_path: Optional[str] = None
) -> int:
    """
    Seeds the loan_products table from synthetic_loans.json.
    Returns the total number of products loaded.
    """
    init_db(db_path)
    existing = get_all_loan_products(db_path=db_path)
    if existing and len(existing) >= 80 and not force_reseed:
        return len(existing)

    target_file = Path(json_path) if json_path else project_root / "data" / "raw" / "synthetic_loans.json"
    if not target_file.exists():
        logger.warning("Catalog json file not found at: %s", target_file)
        return len(existing)

    try:
        with open(target_file, "r", encoding="utf-8") as f:
            loans = json.load(f)

        if force_reseed:
            with get_db_connection(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM loan_products;")
                conn.commit()

        for loan in loans:
            insert_loan_product(loan, db_path=db_path)

        all_loaded = get_all_loan_products(db_path=db_path)
        logger.info("Successfully seeded %d loan products into catalog.", len(all_loaded))
        return len(all_loaded)
    except Exception as e:
        logger.error("Failed to seed catalog from JSON: %s", e)
        return len(existing)


def get_all_loan_products(
    filters: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieves all available loan products from the catalog, with optional filtering
    by category, sub_type, target_audience, min_profit_margin, or max_rate.
    """
    init_db(db_path)
    query_parts = ["SELECT * FROM loan_products"]
    conditions = []
    params: List[Any] = []

    if filters:
        category = filters.get("category")
        if category:
            if isinstance(category, (list, tuple)):
                if len(category) > 0:
                    placeholders = ", ".join(["?"] * len(category))
                    conditions.append(f"LOWER(category) IN ({placeholders})")
                    params.extend([str(c).lower() for c in category])
            else:
                conditions.append("LOWER(category) = LOWER(?)")
                params.append(str(category))

        sub_type = filters.get("sub_type")
        if sub_type:
            conditions.append("LOWER(sub_type) = LOWER(?)")
            params.append(str(sub_type))

        target_audience = filters.get("target_audience")
        if target_audience:
            conditions.append("LOWER(target_audience) = LOWER(?)")
            params.append(str(target_audience))

        min_margin = filters.get("min_margin") or filters.get("min_profit_margin")
        if min_margin is not None:
            conditions.append("bank_margin_percent >= ?")
            params.append(float(min_margin))

        max_rate = filters.get("max_rate")
        if max_rate is not None:
            conditions.append("interest_rate <= ?")
            params.append(float(max_rate))

        max_amount = filters.get("max_amount")
        if max_amount is not None:
            conditions.append("max_amount >= ?")
            params.append(float(max_amount))

    if conditions:
        query_parts.append("WHERE " + " AND ".join(conditions))

    query_parts.append("ORDER BY category ASC, interest_rate ASC;")
    sql = " ".join(query_parts)

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as e:
        raise DBError(f"Failed to fetch loan products: {e}") from e


def get_products_by_category(category: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all loan products for a specific category ordered by interest rate.
    """
    return get_all_loan_products(filters={"category": category}, db_path=db_path)


def get_products_by_target_audience(target_audience: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves loan products matching a target demographic or customer segment.
    """
    return get_all_loan_products(filters={"target_audience": target_audience}, db_path=db_path)


def get_high_profit_products(min_margin: float = 2.5, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves loan products with high bank profitability margin for cross-selling.
    """
    return get_all_loan_products(filters={"min_margin": min_margin}, db_path=db_path)


# --- Lead & Conversation Operations ---

def create_lead(
    profile: Dict[str, Any],
    recommendation: Dict[str, Any],
    user_id: Optional[str] = None,
    db_path: Optional[str] = None
) -> str:
    """
    Generates a unique reference_id (e.g. 'LN-A1B2C3') and persists a new lead combining
    extracted profile data, AI recommendation results, and optional user_id linkage.
    """
    init_db(db_path)
    reference_id = f"LN-{uuid.uuid4().hex[:6].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    preferences_raw = profile.get("preferences", "")
    if isinstance(preferences_raw, (dict, list)):
        preferences_json = json.dumps(preferences_raw)
    else:
        preferences_json = str(preferences_raw or "")

    sql = """
    INSERT INTO leads (
        reference_id, user_id, name, phone, email, employment_type, monthly_income,
        existing_emi, loan_purpose, requested_amount, tenure_years, preferences,
        recommended_product, recommended_rate, estimated_emi, dti_percent,
        eligibility_status, lead_score, status, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    monthly_income = float(profile.get("monthly_income", profile.get("income", 0.0)))
    existing_emi = float(profile.get("existing_emi", profile.get("monthly_debt", 0.0)))
    loan_purpose = profile.get("loan_purpose", profile.get("loan_type", ""))
    requested_amount = float(profile.get("requested_amount", profile.get("desired_amount", 0.0)))
    tenure_years = int(profile.get("tenure_years", 0))

    recommended_product = recommendation.get("recommended_product", recommendation.get("product_name", ""))
    recommended_rate = float(recommendation.get("recommended_rate", recommendation.get("interest_rate", 0.0)))
    estimated_emi = float(recommendation.get("estimated_emi", 0.0))
    dti_percent = float(recommendation.get("dti_percent", recommendation.get("dti", 0.0)))
    eligibility_status = recommendation.get("eligibility_status", "Qualified")
    lead_score = recommendation.get("lead_score", profile.get("lead_score", "Warm"))
    status = profile.get("status", "New")
    effective_user_id = user_id or profile.get("user_id")

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (
                reference_id,
                effective_user_id,
                profile.get("name"),
                profile.get("phone"),
                profile.get("email"),
                profile.get("employment_type"),
                monthly_income,
                existing_emi,
                loan_purpose,
                requested_amount,
                tenure_years,
                preferences_json,
                recommended_product,
                recommended_rate,
                estimated_emi,
                dti_percent,
                eligibility_status,
                lead_score,
                status,
                created_at
            ))
            conn.commit()
        return reference_id
    except sqlite3.Error as e:
        raise DBError(f"Failed to create lead record: {e}") from e


def get_all_leads(filters: Optional[Dict[str, Any]] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all leads from the database, with optional filtering by status,
    loan_purpose, min_income, max_income, eligibility_status, lead_score, or user_id.
    """
    init_db(db_path)
    query_parts = ["SELECT * FROM leads"]
    conditions = []
    params: List[Any] = []

    if filters:
        if filters.get("user_id"):
            conditions.append("user_id = ?")
            params.append(filters["user_id"])

        status_filter = filters.get("status")
        if status_filter:
            if isinstance(status_filter, (list, tuple)):
                if len(status_filter) > 0:
                    placeholders = ", ".join(["?"] * len(status_filter))
                    conditions.append(f"status IN ({placeholders})")
                    params.extend(status_filter)
            else:
                conditions.append("status = ?")
                params.append(status_filter)

        purpose_filter = filters.get("loan_purpose")
        if purpose_filter:
            if isinstance(purpose_filter, (list, tuple)):
                if len(purpose_filter) > 0:
                    placeholders = ", ".join(["?"] * len(purpose_filter))
                    conditions.append(f"LOWER(loan_purpose) IN ({placeholders})")
                    params.extend([str(p).lower() for p in purpose_filter])
            else:
                conditions.append("LOWER(loan_purpose) = LOWER(?)")
                params.append(purpose_filter)

        if filters.get("min_income") is not None:
            conditions.append("monthly_income >= ?")
            params.append(float(filters["min_income"]))
        if filters.get("max_income") is not None:
            conditions.append("monthly_income <= ?")
            params.append(float(filters["max_income"]))
        if filters.get("eligibility_status"):
            conditions.append("eligibility_status = ?")
            params.append(filters["eligibility_status"])
        if filters.get("lead_score"):
            conditions.append("lead_score = ?")
            params.append(filters["lead_score"])

    if conditions:
        query_parts.append("WHERE " + " AND ".join(conditions))

    query_parts.append("ORDER BY id DESC;")
    sql = " ".join(query_parts)

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as e:
        raise DBError(f"Failed to retrieve leads: {e}") from e


def get_leads_by_user(user_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves only the leads submitted by a specific user for strict customer isolation.
    """
    return get_all_leads(filters={"user_id": user_id}, db_path=db_path)


def update_lead_status(reference_id: str, new_status: str, db_path: Optional[str] = None) -> None:
    """
    Updates the status of a lead (e.g. 'New', 'Contacted', 'Converted', 'Rejected').
    """
    init_db(db_path)
    sql = "UPDATE leads SET status = ? WHERE reference_id = ?;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (new_status, reference_id))
            conn.commit()
    except sqlite3.Error as e:
        raise DBError(f"Failed to update status for lead '{reference_id}': {e}") from e


def save_conversation_turn(
    lead_reference_id: Optional[str],
    role: str,
    message: str,
    stage: str,
    user_id: Optional[str] = None,
    db_path: Optional[str] = None
) -> None:
    """
    Persists a single turn in the conversational session with optional user_id isolation.
    """
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    sql = """
    INSERT INTO conversations (lead_reference_id, user_id, role, message, stage, timestamp)
    VALUES (?, ?, ?, ?, ?, ?);
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (lead_reference_id, user_id, role, message, stage, timestamp))
            conn.commit()
    except sqlite3.Error as e:
        raise DBError(f"Failed to save conversation turn: {e}") from e


def get_conversation_by_lead(reference_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all conversation turns associated with a given lead reference_id.
    """
    init_db(db_path)
    sql = "SELECT * FROM conversations WHERE lead_reference_id = ? ORDER BY id ASC;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (reference_id,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as e:
        raise DBError(f"Failed to retrieve conversation for lead '{reference_id}': {e}") from e


def get_conversation_by_user(user_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all conversation turns associated with a given customer user_id.
    """
    init_db(db_path)
    sql = "SELECT * FROM conversations WHERE user_id = ? ORDER BY id ASC;"
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (user_id,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as e:
        raise DBError(f"Failed to retrieve conversation for user '{user_id}': {e}") from e


def get_lead_kpis(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Calculates key metrics for the marketing/admin dashboard:
    total_leads, prequalified_leads count, total_requested_volume sum,
    hot/warm/cold breakdowns, and conversion metrics.
    """
    init_db(db_path)
    sql = """
    SELECT
        COUNT(*) AS total_leads,
        SUM(CASE WHEN eligibility_status = 'Qualified' THEN 1 ELSE 0 END) AS prequalified_leads,
        COALESCE(SUM(requested_amount), 0.0) AS total_requested_volume,
        SUM(CASE WHEN lead_score = 'Hot' THEN 1 ELSE 0 END) AS hot_leads,
        SUM(CASE WHEN lead_score = 'Warm' THEN 1 ELSE 0 END) AS warm_leads,
        SUM(CASE WHEN lead_score = 'Cold' THEN 1 ELSE 0 END) AS cold_leads,
        SUM(CASE WHEN status = 'Converted' THEN 1 ELSE 0 END) AS converted_leads,
        SUM(CASE WHEN status = 'Contacted' THEN 1 ELSE 0 END) AS contacted_leads
    FROM leads;
    """
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            row = cursor.fetchone()
            if row:
                total = int(row["total_leads"] or 0)
                converted = int(row["converted_leads"] or 0)
                prequal = int(row["prequalified_leads"] or 0)
                conv_rate = (converted / total * 100.0) if total > 0 else 0.0
                prequal_rate = (prequal / total * 100.0) if total > 0 else 0.0

                return {
                    "total_leads": total,
                    "prequalified_leads": prequal,
                    "total_requested_volume": float(row["total_requested_volume"] or 0.0),
                    "hot_leads": int(row["hot_leads"] or 0),
                    "warm_leads": int(row["warm_leads"] or 0),
                    "cold_leads": int(row["cold_leads"] or 0),
                    "converted_leads": converted,
                    "contacted_leads": int(row["contacted_leads"] or 0),
                    "conversion_rate": conv_rate,
                    "prequal_rate": prequal_rate
                }
            return {
                "total_leads": 0,
                "prequalified_leads": 0,
                "total_requested_volume": 0.0,
                "hot_leads": 0,
                "warm_leads": 0,
                "cold_leads": 0,
                "converted_leads": 0,
                "contacted_leads": 0,
                "conversion_rate": 0.0,
                "prequal_rate": 0.0
            }
    except sqlite3.Error as e:
        raise DBError(f"Failed to calculate lead KPIs: {e}") from e
