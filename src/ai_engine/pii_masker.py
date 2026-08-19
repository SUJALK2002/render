"""
PII Masking and Sanitization Module for LoanLead AI.

Protects sensitive customer data before sending conversational prompts to third-party LLMs.
The original unmasked user inputs are retained for local SQLite storage and internal
profile extraction (Phase 7), while outbound LLM messages are scrubbed.
"""

from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Compiled Regex Patterns
EMAIL_REGEX = re.compile(
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
)

PAN_REGEX = re.compile(
    r'\b[A-Z]{5}[0-9]{4}[A-Z]\b',
    re.IGNORECASE
)

AADHAAR_REGEX = re.compile(
    r'\b\d{4}[\s-]\d{4}[\s-]\d{4}\b|\b[2-9]\d{11}\b'
)

PHONE_REGEX = re.compile(
    r'(?:(?:\+91[\s-]?|0)?)(?:[6-9]\d{4}[\s-]?\d{5}|[6-9]\d{2}[\s-]?\d{3}[\s-]?\d{4}|[6-9]\d{9})\b'
)

# Pattern priority ordering and tokens
PII_PATTERNS = [
    ("EMAIL", EMAIL_REGEX, "[EMAIL_MASKED]"),
    ("PAN", PAN_REGEX, "[PAN_MASKED]"),
    ("AADHAAR", AADHAAR_REGEX, "[AADHAAR_MASKED]"),
    ("PHONE", PHONE_REGEX, "[PHONE_MASKED]"),
]


def _redact_snippet(val: str) -> str:
    """
    Partially redacts a sensitive string snippet showing only first 2 and last 2 characters.
    Ensures that internal detection logs/telemetry do not store or leak raw PII.
    """
    cleaned = val.strip()
    if len(cleaned) <= 4:
        return f"{cleaned[:1]}***{cleaned[-1:]}" if len(cleaned) > 1 else "***"
    return f"{cleaned[:2]}***{cleaned[-2:]}"


def mask_pii(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Scans text for sensitive PII (Phone, Email, PAN, Aadhaar) and replaces matches
    with privacy tokens like [PHONE_MASKED], [EMAIL_MASKED], etc.

    Args:
        text: Raw user input text.

    Returns:
        tuple containing:
            - masked_text: The sanitized string safe for LLM transmission.
            - detections: List of detection dictionaries with type, partially redacted snippet,
                          and start index position.
    """
    if not text:
        return "", []

    all_matches = []
    # Collect all matches across patterns
    for p_type, regex, token in PII_PATTERNS:
        for match in regex.finditer(text):
            all_matches.append({
                "type": p_type,
                "start": match.start(),
                "end": match.end(),
                "token": token,
                "raw_snippet": match.group()
            })

    # Sort matches by start position ascending, then longest match first
    all_matches.sort(key=lambda m: (m["start"], -(m["end"] - m["start"])))

    # Filter out overlapping match ranges
    filtered_matches = []
    last_end = -1
    for m in all_matches:
        if m["start"] >= last_end:
            filtered_matches.append(m)
            last_end = m["end"]

    # Build masked string and telemetry detection records
    detections: List[Dict[str, Any]] = []
    output_parts = []
    cursor = 0

    for m in filtered_matches:
        output_parts.append(text[cursor:m["start"]])
        output_parts.append(m["token"])
        cursor = m["end"]

        detections.append({
            "type": m["type"],
            "original_snippet_redacted": _redact_snippet(m["raw_snippet"]),
            "position": m["start"]
        })

    output_parts.append(text[cursor:])
    masked_text = "".join(output_parts)

    return masked_text, detections


def get_pii_summary(detections: List[Dict[str, Any]]) -> str:
    """
    Generates a concise, user-friendly summary string of detected and masked PII items.
    """
    if not detections:
        return "No sensitive information detected"

    total = len(detections)
    total_str = f"{total} item{'s' if total != 1 else ''} masked"

    counts: Dict[str, int] = {}
    for d in detections:
        t = d.get("type", "UNKNOWN")
        counts[t] = counts.get(t, 0) + 1

    type_labels = {
        "PHONE": ("phone number", "phone numbers"),
        "EMAIL": ("email address", "email addresses"),
        "PAN": ("PAN number", "PAN numbers"),
        "AADHAAR": ("Aadhaar number", "Aadhaar numbers"),
    }

    details = []
    for key in ["PHONE", "EMAIL", "PAN", "AADHAAR"]:
        if key in counts:
            c = counts[key]
            singular, plural = type_labels[key]
            label = singular if c == 1 else plural
            details.append(f"{c} {label}")

    for key, c in counts.items():
        if key not in type_labels:
            details.append(f"{c} {key.lower()} item{'s' if c != 1 else ''}")

    return f"{total_str}: {', '.join(details)}"


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=== Testing PII Masker Module ===")

    sample_text = (
        "Hi, my name is Rohan Mehta. You can reach me at rohan.mehta@example.com "
        "or call me at +91 98765 43210. My PAN is ABCDE1234F and my Aadhaar number "
        "is 2345 6789 0123. I earn Rs. 75,000 monthly and need a Rs. 20,00,000 loan."
    )

    print("Original Text:\n", sample_text, "\n")

    masked, detections_list = mask_pii(sample_text)

    print("Masked Text:\n", masked, "\n")
    print("Detections Records:")
    for d in detections_list:
        print(f" - Type: {d['type']}, Redacted: {d['original_snippet_redacted']}, Position: {d['position']}")

    summary = get_pii_summary(detections_list)
    print("\nSummary String:", summary)

    # Empty detections case test
    empty_summary = get_pii_summary([])
    print("Empty Detections Summary:", empty_summary)

    print("\n=== PII Masker verification complete ===")
