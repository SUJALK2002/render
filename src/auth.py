"""
Authentication and Session Isolation Module for LoanLead AI.
Handles password hashing, user registration, authentication, and role separation.
"""

from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Optional, Tuple
import uuid

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import ADMIN_DEMO_PASSWORD
from src.database import db_handler

logger = logging.getLogger(__name__)

SALT = "loanlead_ai_secure_salt_2026"


# ==============================================================================
# 1. VALIDATORS
# ==============================================================================

def validate_email(email: str) -> Tuple[bool, str]:
    """
    Validates email format strictly.
    Rejects malformed values such as '@gmail.com', 'gmail.com', 'pune', etc.
    Returns (is_valid, normalized_email_or_error_message).
    """
    if not email or not isinstance(email, str):
        return False, "Email address is required."
    clean = email.strip().lower()
    pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    if not re.match(pattern, clean):
        return False, "Please enter a valid email address (e.g. name@example.com)."
    parts = clean.split("@")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return False, "Invalid email format."
    domain_parts = parts[1].split(".")
    if len(domain_parts) < 2 or any(len(p) == 0 for p in domain_parts):
        return False, "Invalid email domain format."
    return True, clean


def validate_phone(phone: str, allow_demo: bool = False) -> Tuple[bool, str]:
    """
    Validates 10-digit Indian phone number format.
    Accepts numbers starting with 6, 7, 8, 9, with optional +91 prefix.
    Returns (is_valid, normalized_10_digit_phone_or_error_message).
    """
    if not phone or not isinstance(phone, str):
        return False, "Phone number is required."
    clean = re.sub(r"[\s\-\(\)]", "", phone.strip())
    if clean.startswith("+91"):
        clean = clean[3:]
    elif clean.startswith("91") and len(clean) == 12:
        clean = clean[2:]
    elif clean.startswith("0") and len(clean) == 11:
        clean = clean[1:]

    if not re.match(r"^[6-9]\d{9}$", clean):
        if allow_demo and clean == "0000000000":
            return True, clean
        return False, "Please enter a valid 10-digit Indian mobile number starting with 6, 7, 8, or 9."
    return True, clean


# ==============================================================================
# 2. PASSWORD SECURITY
# ==============================================================================

def hash_password(password: str) -> str:
    """Hashes a password with SHA-256 and salt."""
    return hashlib.sha256(f"{SALT}:{password}".encode("utf-8")).hexdigest()


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored hash."""
    return hash_password(password) == stored_hash


# ==============================================================================
# 3. SEED DEFAULT USERS
# ==============================================================================

def seed_default_users() -> None:
    """
    Initializes default system accounts (Executive Admin and Demo Customers)
    if they do not already exist in the database.
    """
    db_handler.init_db()

    # 1. Seed Admin Account
    admin_user = db_handler.get_user_by_username("admin")
    if not admin_user:
        db_handler.create_user(
            username="admin",
            password_hash=hash_password(ADMIN_DEMO_PASSWORD),
            role="admin",
            full_name="Executive Administrator",
            email="admin@loanlead.bank",
            phone="9999999999"
        )

    # 2. Seed Demo Customers
    demo_customers = [
        {
            "username": "rohan",
            "password": "password123",
            "full_name": "Rohan Mehta",
            "email": "rohan.mehta@example.com",
            "phone": "9876543210"
        },
        {
            "username": "ananya",
            "password": "password123",
            "full_name": "Ananya Rao",
            "email": "ananya.rao@example.com",
            "phone": "9876543211"
        },
        {
            "username": "vikram",
            "password": "password123",
            "full_name": "Vikram Nair",
            "email": "vikram.nair@example.com",
            "phone": "9876543212"
        }
    ]

    for cust in demo_customers:
        existing = db_handler.get_user_by_username(cust["username"])
        if not existing:
            db_handler.create_user(
                username=cust["username"],
                password_hash=hash_password(cust["password"]),
                role="customer",
                full_name=cust["full_name"],
                email=cust["email"],
                phone=cust["phone"]
            )


# ==============================================================================
# 4. CUSTOMER AUTHENTICATION & SIGNUP
# ==============================================================================

def register_customer(
    full_name: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str
) -> Dict[str, Any]:
    """
    Registers a new customer account with strict validation.
    Enforces unique email and phone, secure password hashing, and returns customer record.
    """
    db_handler.init_db()

    # 1. Full name validation
    clean_name = (full_name or "").strip()
    if len(clean_name) < 2:
        raise ValueError("Please enter your full name (at least 2 characters).")

    # 2. Email validation
    email_ok, clean_email = validate_email(email)
    if not email_ok:
        raise ValueError(clean_email)

    # 3. Phone validation
    phone_ok, clean_phone = validate_phone(phone)
    if not phone_ok:
        raise ValueError(clean_phone)

    # 4. Password validation
    clean_pwd = password or ""
    if len(clean_pwd) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if clean_pwd != (confirm_password or ""):
        raise ValueError("Passwords do not match. Please re-enter your password.")

    # 5. Uniqueness checks
    existing_email_user = db_handler.get_user_by_email(clean_email)
    if existing_email_user:
        raise ValueError("An account with this email already exists. Please log in.")

    existing_phone_user = db_handler.get_user_by_phone(clean_phone)
    if existing_phone_user:
        raise ValueError("An account with this phone number already exists.")

    # Generate a unique username derived from email or name
    base_username = re.sub(r"[^a-zA-Z0-9]", "", clean_email.split("@")[0].lower())
    if not base_username:
        base_username = "customer"
    candidate_username = base_username
    counter = 1
    while db_handler.get_user_by_username(candidate_username):
        candidate_username = f"{base_username}_{counter}"
        counter += 1

    pwd_hash = hash_password(clean_pwd)
    created = db_handler.create_user(
        username=candidate_username,
        password_hash=pwd_hash,
        role="customer",
        full_name=clean_name,
        email=clean_email,
        phone=clean_phone
    )
    return created


def authenticate_customer(identifier: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Authenticates a customer using either email address or username.
    Returns user dict on success, None on invalid credentials.
    """
    seed_default_users()
    clean_id = (identifier or "").strip().lower()
    clean_pwd = password or ""
    if not clean_id or not clean_pwd:
        return None

    user = db_handler.get_user_by_identifier(clean_id)
    if not user:
        return None

    if user.get("role") != "customer":
        # Cannot log in as admin via customer portal
        return None

    if verify_password(clean_pwd, user.get("password_hash", "")):
        return {
            "user_id": user.get("user_id"),
            "username": user.get("username"),
            "role": "customer",
            "full_name": user.get("full_name") or user.get("username", "Customer"),
            "email": user.get("email") or "",
            "phone": user.get("phone") or ""
        }

    return None


def authenticate_admin(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Authenticates an administrator. Returns user dict on success, None on failure.
    """
    seed_default_users()
    clean_user = (username or "").strip().lower()
    clean_pwd = password or ""
    if not clean_user or not clean_pwd:
        return None

    user = db_handler.get_user_by_username(clean_user)
    if not user or user.get("role") != "admin":
        return None

    if verify_password(clean_pwd, user.get("password_hash", "")):
        return {
            "user_id": user.get("user_id"),
            "username": user.get("username"),
            "role": "admin",
            "full_name": user.get("full_name") or "Administrator",
            "email": user.get("email") or ""
        }

    return None


# ==============================================================================
# 5. BACKWARD COMPATIBILITY HELPERS
# ==============================================================================

def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Backward-compatible general authenticator for legacy callers.
    """
    seed_default_users()
    clean_username = username.strip().lower()
    user = db_handler.get_user_by_identifier(clean_username)

    if not user:
        return None

    if verify_password(password.strip(), user.get("password_hash", "")):
        return {
            "user_id": user.get("user_id"),
            "username": user.get("username"),
            "role": user.get("role", "customer"),
            "full_name": user.get("full_name") or user.get("username"),
            "email": user.get("email") or "",
            "phone": user.get("phone") or ""
        }

    return None


def register_user(
    username: str,
    password: str,
    role: str = "customer",
    full_name: str = "",
    email: str = ""
) -> Dict[str, Any]:
    """
    Backward-compatible user registration for legacy callers.
    """
    db_handler.init_db()
    clean_username = username.strip().lower()

    if not clean_username:
        raise ValueError("Username cannot be empty.")
    if len(password.strip()) < 4:
        raise ValueError("Password must be at least 4 characters long.")

    existing = db_handler.get_user_by_username(clean_username)
    if existing:
        raise ValueError(f"Username '{clean_username}' is already taken.")

    pwd_hash = hash_password(password.strip())
    created = db_handler.create_user(
        username=clean_username,
        password_hash=pwd_hash,
        role=role,
        full_name=full_name.strip() or clean_username.capitalize(),
        email=email.strip()
    )
    return created


def create_guest_session() -> Dict[str, Any]:
    """
    Creates an isolated guest customer session without requiring formal registration.
    """
    guest_id = f"GUEST-{uuid.uuid4().hex[:8].upper()}"
    return {
        "user_id": guest_id,
        "username": f"guest_{guest_id.lower()}",
        "role": "customer",
        "full_name": "Guest Customer",
        "email": "",
        "phone": ""
    }

