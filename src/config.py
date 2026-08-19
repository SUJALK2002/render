import os
import sys
import warnings
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# Load environment variables from .env file at import time
load_dotenv()

# Module-level configuration constants
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")
DTI_THRESHOLD: float = float(os.getenv("DTI_THRESHOLD", "0.55"))
DB_PATH: str = os.getenv("DB_PATH", "data/loan_leads.db")
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_store")

# Friendly warning if GROQ_API_KEY is missing
if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
    warning_msg = (
        "[LoanLead AI Notice] GROQ_API_KEY is not configured or is using the default placeholder. "
        "The application will run in degraded/mock mode until a valid key is provided in .env."
    )
    print(f"\n⚠️  {warning_msg}\n", file=sys.stderr)
    warnings.warn(warning_msg, UserWarning, stacklevel=2)

# Tunable placeholders for later phases
ADMIN_DEMO_PASSWORD: str = os.getenv("ADMIN_DEMO_PASSWORD", "admin123")
MIN_INCOME_DEFAULT: float = float(os.getenv("MIN_INCOME_DEFAULT", "25000.0"))
LOAN_CATEGORIES: list[str] = ["Home", "Personal", "EV", "Business"]
MAX_LOAN_TENURE_YEARS: int = 30
DEFAULT_CURRENCY: str = "USD"
