# LoanLead AI: GenAI Loan Lead Platform

An AI-powered loan marketing assistant that converts anonymous website visitors into qualified, product-matched leads through intelligent conversational profiling, RAG-grounded policy advisory, and deterministic financial affordability assessment.

---

## 🎯 Problem Statement & Solution Mapping

| Problem Requirement | Platform Feature | How It Solves It |
| :--- | :--- | :--- |
| **Anonymous Drop-offs** | Multi-Stage Conversational Agent | Engages website visitors in a warm, consultative 6-stage dialog (Discover $\to$ Qualify $\to$ Specify $\to$ Advise $\to$ Recommend $\to$ Convert) rather than forcing static, intimidating multi-page application forms. |
| **Privacy & PII Exposure** | On-the-fly PII Sanitization | Automatically detects and masks Indian phone numbers, emails, PAN cards, and Aadhaar numbers before sending prompts to third-party LLMs, keeping sensitive data strictly on-premises. |
| **Policy Inaccuracies & Hallucinations** | Grounded Policy RAG (ChromaDB) | Indexes official bank policy documentation and retrieves precise semantic chunks for queries on prepayment, processing timelines, KYC rules, and DTI limits without hallucination. |
| **Unreliable Financial Math** | Deterministic Recommendation Engine | Completely separates mathematical computation (reducing-balance EMI & DTI %) from LLMs. Zero financial hallucinations; every figure is mathematically verified. |
| **Over-Leveraged Borrowers** | Intelligent Counter-Offer Engine | Automatically analyzes debt capacity and formulates alternative solutions (tenure extensions or principal adjustments) to bring high DTI borrowers into compliant qualification bands. |
| **Lead Prioritization & Follow-up** | Executive Marketing Dashboard & SQLite CRM | Automatically scores leads (🔥 Hot / 🟡 Warm / ❄️ Cold), tracks lead lifecycles, and logs full conversational transcripts for rapid relationship manager outreach. |

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    User([Customer / Website Visitor]) --> UI[Streamlit Customer Portal]
    UI --> PII[PII Sanitizer & Masker]
    PII --> Agent[6-Stage Conversational Agent]
    
    Agent -->|Query Policy| RAG[RAG Policy Retriever\nChromaDB Vector Store]
    Agent -->|Extract Profile| Extractor[Profile Extractor\nGroq LLM JSON-Mode]
    
    Extractor --> State[(Validated Customer Profile)]
    State --> Engine[Deterministic Recommendation Engine\nEMI & DTI Calculator]
    
    Engine --> Cards[Pre-Qualification Cards\n& Counter-Offers]
    Cards --> Consent[Lead Consent & Submission]
    
    Consent --> DB[(SQLite CRM Database\nLeads & Transcripts)]
    DB --> Admin[Executive Marketing Dashboard\nAnalytics, Filtering & CSV Export]
```

---

## 🚀 Quick Setup & Installation

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.10 – 3.14)
- Pip and virtual environment support

### 2. Clone and Setup Environment
```bash
# Clone the repository
git clone <repo-url>
cd cognizant-genai-loan-app

# Create and activate virtual environment
python -m venv .venv

# On Windows:
.\.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the sample environment file and add your Groq API key:
```bash
cp .env.example .env
```
Edit `.env` and set your credentials:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
MODEL_NAME=openai/gpt-oss-120b
DTI_THRESHOLD=0.55
DB_PATH=data/loan_leads.db
CHROMA_PERSIST_DIR=data/chroma_store
ADMIN_DEMO_PASSWORD=admin123
```
*(Note: If `GROQ_API_KEY` is not provided, the platform gracefully operates in offline demo mode with deterministic mock fallbacks).*

### 5. Run Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔑 Demo Credentials

| Portal Area | Access Mechanism | Demo Passcode |
| :--- | :--- | :--- |
| **Customer Portal** | Sidebar Navigation $\to$ "Customer" | Public / No password required |
| **Marketing Dashboard** | Sidebar Navigation $\to$ "Marketing Dashboard" | `admin123` |

---

## 🔮 Future Roadmap

1. **WhatsApp & Omnichannel Integration**: Integrate via Twilio / Meta WhatsApp Business API for end-to-end conversational qualification and automated follow-ups directly in WhatsApp.
2. **Enterprise Core Banking & CRM Connectors**: Out-of-the-box bidirectional synchronization with Salesforce Financial Services Cloud, HubSpot, and LeadSquared.
3. **Multi-Lingual Indic Speech Support**: Real-time voice interaction across 12+ Indian regional languages (Hindi, Tamil, Telugu, Marathi, Bengali, Kannada, Gujarati, etc.) using Bhashini and Sarvam AI models.
