"""
Comprehensive Unit Tests for Customer Authentication, Input Validation,
Lead Association, and Strict Contact Separation.
"""

import os
from pathlib import Path
import pytest
import sqlite3
import tempfile

from src import auth
from src.ai_engine import conversation_agent, profile_extractor
from src.ai_engine.conversation_agent import ConversationStage
from src.database import db_handler


@pytest.fixture
def temp_db():
    """Creates an isolated temporary database for test runs."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db_handler.init_db(db_path=path)
    yield path
    try:
        os.remove(path)
    except Exception:
        pass


class TestValidationAndSecurity:
    """Tests for email, phone validation and password hashing."""

    def test_email_validation_valid_cases(self):
        valid_cases = [
            "rohan.mehta@example.com",
            "test.user+tag@domain.co.in",
            "suraj_123@sub.domain.org",
            "  USER@DOMAIN.COM  "
        ]
        for email in valid_cases:
            ok, clean = auth.validate_email(email)
            assert ok is True
            assert "@" in clean
            assert clean == clean.lower().strip()

    def test_email_validation_invalid_cases(self):
        invalid_cases = [
            "@gmail.com",
            "pune",
            "gmail.com",
            "suraj@",
            "suraj@gmail",
            "",
            None,
            "user@.com",
            "user@domain..com"
        ]
        for email in invalid_cases:
            ok, msg = auth.validate_email(email)
            assert ok is False
            assert "email" in msg.lower()

    def test_phone_validation_valid_cases(self):
        valid_cases = [
            ("9876543210", "9876543210"),
            ("+91 98765 43210", "9876543210"),
            ("919876543210", "9876543210"),
            ("8123456789", "8123456789"),
            ("7000000000", "7000000000"),
            ("6999999999", "6999999999"),
        ]
        for raw, expected in valid_cases:
            ok, clean = auth.validate_phone(raw)
            assert ok is True
            assert clean == expected

    def test_phone_validation_invalid_cases(self):
        invalid_cases = [
            "0000000000",
            "1234567890",
            "5555555555",
            "98765",
            "987654321000",
            "abcdefghij",
            "",
            None
        ]
        for raw in invalid_cases:
            ok, msg = auth.validate_phone(raw)
            assert ok is False
            assert "mobile" in msg.lower() or "phone" in msg.lower()

    def test_phone_validation_allow_demo(self):
        ok, clean = auth.validate_phone("0000000000", allow_demo=True)
        assert ok is True
        assert clean == "0000000000"

    def test_password_hashing_security(self):
        pwd = "superSecretPassword123"
        pwd_hash = auth.hash_password(pwd)
        assert pwd not in pwd_hash
        assert len(pwd_hash) == 64
        assert auth.verify_password(pwd, pwd_hash) is True
        assert auth.verify_password("wrongPassword", pwd_hash) is False


class TestCustomerRegistrationAndLogin:
    """Tests for Customer Signup, Login, and Isolation."""

    def test_register_customer_success(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)
        
        user = auth.register_customer(
            full_name="Priya Sharma",
            email="priya.sharma@example.com",
            phone="9876543210",
            password="securePassword123",
            confirm_password="securePassword123"
        )
        assert user is not None
        assert user["full_name"] == "Priya Sharma"
        assert user["email"] == "priya.sharma@example.com"
        assert user["phone"] == "9876543210"
        assert user["role"] == "customer"
        assert user["user_id"].startswith("USR-")

        # Verify password is not stored in plaintext
        stored_user = db_handler.get_user_by_email("priya.sharma@example.com", db_path=temp_db)
        assert stored_user["password_hash"] != "securePassword123"
        assert auth.verify_password("securePassword123", stored_user["password_hash"]) is True

    def test_register_customer_duplicate_email(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)

        auth.register_customer(
            full_name="Priya Sharma",
            email="priya@example.com",
            phone="9876543210",
            password="securePassword123",
            confirm_password="securePassword123"
        )

        with pytest.raises(ValueError, match="already exists"):
            auth.register_customer(
                full_name="Priya Duplicate",
                email="priya@example.com",
                phone="9876543211",
                password="securePassword123",
                confirm_password="securePassword123"
            )

    def test_register_customer_duplicate_phone(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)

        auth.register_customer(
            full_name="Priya Sharma",
            email="priya1@example.com",
            phone="9876543210",
            password="securePassword123",
            confirm_password="securePassword123"
        )

        with pytest.raises(ValueError, match="already exists"):
            auth.register_customer(
                full_name="Another Person",
                email="another@example.com",
                phone="9876543210",
                password="securePassword123",
                confirm_password="securePassword123"
            )

    def test_register_customer_password_mismatch(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)

        with pytest.raises(ValueError, match="do not match"):
            auth.register_customer(
                full_name="Test User",
                email="test@example.com",
                phone="9876543210",
                password="password123",
                confirm_password="mismatchPassword"
            )

    def test_authenticate_customer_via_email_and_username(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)

        reg_user = auth.register_customer(
            full_name="Rahul Verma",
            email="rahul.verma@example.com",
            phone="9812345678",
            password="mySecretPassword",
            confirm_password="mySecretPassword"
        )
        username = reg_user["username"]

        # Authenticate via Email
        auth_by_email = auth.authenticate_customer("rahul.verma@example.com", "mySecretPassword")
        assert auth_by_email is not None
        assert auth_by_email["user_id"] == reg_user["user_id"]
        assert auth_by_email["full_name"] == "Rahul Verma"

        # Authenticate via Username
        auth_by_user = auth.authenticate_customer(username, "mySecretPassword")
        assert auth_by_user is not None
        assert auth_by_user["user_id"] == reg_user["user_id"]

        # Wrong password
        assert auth.authenticate_customer("rahul.verma@example.com", "wrongPwd") is None
        # Non-existent user
        assert auth.authenticate_customer("nonexistent@example.com", "pwd") is None

    def test_admin_cannot_login_as_customer(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)
        auth.seed_default_users()

        # Admin trying to login via customer portal
        cust_auth = auth.authenticate_customer("admin", "admin123")
        assert cust_auth is None

        # Admin login via admin portal
        admin_auth = auth.authenticate_admin("admin", "admin123")
        assert admin_auth is not None
        assert admin_auth["role"] == "admin"


class TestConversationalContactSeparation:
    """Tests ensuring conversational AI never elicits contact details in chat."""

    def test_nbq_does_not_contain_contact_fields(self):
        """Verify _NBQ_QUESTIONS has no questions for name, phone, email."""
        for field in ["name", "phone", "email", "address", "contact"]:
            assert field not in conversation_agent._NBQ_QUESTIONS

    def test_field_priority_order_has_only_financial_fields(self):
        """Verify FIELD_PRIORITY_ORDER contains only financial parameters."""
        expected_fields = [
            "loan_purpose",
            "monthly_income",
            "employment_type",
            "existing_emi",
            "requested_amount",
            "tenure_years"
        ]
        assert profile_extractor.FIELD_PRIORITY_ORDER == expected_fields
        for field in ["name", "phone", "email"]:
            assert field not in profile_extractor.FIELD_PRIORITY_ORDER

    def test_stage_progression_without_contact_details(self):
        """
        Verify stage progresses to RECOMMENDATION and LEAD_CONVERSION
        even when contact details (name, phone, email) are completely absent.
        """
        profile = {
            "loan_purpose": "Home Loan",
            "monthly_income": 85000.0,
            "employment_type": "Salaried",
            "existing_emi": 5000.0,
            "requested_amount": 4000000.0,
            "tenure_years": 20
        }
        # Before recommendation is generated
        assert conversation_agent.determine_current_stage(profile) == ConversationStage.RECOMMENDATION

        # After recommendation is generated
        profile["recommendation_generated"] = True
        assert conversation_agent.determine_current_stage(profile) == ConversationStage.LEAD_CONVERSION

        # After form submission
        profile["lead_reference_id"] = "LEAD-REF-12345"
        assert conversation_agent.determine_current_stage(profile) == ConversationStage.CALLBACK_BOOKING

    def test_prompt_includes_contact_privacy_mandate(self):
        """Verify build_stage_prompt explicitly commands never to ask for contact details."""
        profile = {
            "loan_purpose": "Home Loan",
            "monthly_income": 85000.0,
            "employment_type": "Salaried",
            "existing_emi": 0.0,
            "requested_amount": 3500000.0,
            "tenure_years": 15,
            "recommendation_generated": True
        }
        stage = conversation_agent.determine_current_stage(profile)
        customer_ctx = conversation_agent.build_customer_context(
            profile=profile,
            stage=stage
        )
        prompt = conversation_agent.build_stage_prompt(
            customer_context=customer_ctx
        )
        assert "NEVER ask the customer for phone number, email address" in prompt
        assert "Formalize Your Application & Book Callback" in prompt


class TestLeadPersistenceWithCustomerLinking:
    """Tests lead creation linked to authenticated customer ID."""

    def test_create_lead_with_user_id(self, temp_db, monkeypatch):
        monkeypatch.setattr(db_handler, "DB_PATH", temp_db)

        customer_user = auth.register_customer(
            full_name="Deepak Kumar",
            email="deepak.kumar@example.com",
            phone="9876543210",
            password="password123",
            confirm_password="password123"
        )
        cust_id = customer_user["user_id"]

        profile = {
            "name": "Deepak Kumar",
            "email": "deepak.kumar@example.com",
            "phone": "9876543210",
            "loan_purpose": "Personal Loan",
            "monthly_income": 75000.0,
            "employment_type": "Salaried",
            "existing_emi": 0.0,
            "requested_amount": 500000.0,
            "tenure_years": 3,
            "lead_score": 85
        }

        top_rec = {
            "product_name": "CredAI Quick Personal Loan",
            "category": "Personal Loan",
            "interest_rate": 10.25,
            "tenure_years": 3,
            "monthly_emi": 16194,
            "max_loan_amount": 1500000,
            "dti_ratio": 21.6,
            "status": "APPROVED",
            "lead_score": 85
        }

        lead_id = db_handler.create_lead(profile, top_rec, user_id=cust_id, db_path=temp_db)
        assert lead_id is not None
        assert lead_id.startswith("LN-")

        # Fetch lead from DB and verify customer linking
        leads = db_handler.get_all_leads(db_path=temp_db)
        matched_lead = next((l for l in leads if l.get("reference_id") == lead_id), None)
        assert matched_lead is not None
        assert matched_lead.get("user_id") == cust_id
        assert matched_lead.get("name") == "Deepak Kumar"
        assert matched_lead.get("email") == "deepak.kumar@example.com"
        assert matched_lead.get("phone") == "9876543210"
