"""
Voice Handler Module for LoanLead AI.
Provides Text-to-Speech (TTS) conversion using gTTS for conversational responses.
"""

import io
import logging
from pathlib import Path
import re
import sys
from typing import Optional
from gtts import gTTS

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)


def _clean_text_for_speech(text: str) -> str:
    """Removes Markdown syntax, code blocks, bullet markers, and emojis for clean speech output."""
    if not text:
        return ""
    # Strip HTML tags
    cleaned = re.sub(r'<[^>]+>', ' ', text)
    # Strip Markdown links [text](url) -> text
    cleaned = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', cleaned)
    # Strip bold/italic asterisks & underscores
    cleaned = re.sub(r'[*_~`#]', ' ', cleaned)
    # Replace Rupee symbol with words
    cleaned = cleaned.replace('₹', ' Rupees ').replace('Rs.', ' Rupees ')
    # Normalize excessive whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def text_to_speech(text: str, lang: str = "en") -> Optional[bytes]:
    """
    Converts input text to MP3 audio bytes using gTTS.
    Fails gracefully and returns None if offline or if an error occurs.

    Args:
        text: Assistant text content to synthesize.
        lang: Language code (default 'en').

    Returns:
        bytes: MP3 audio data bytes, or None on failure.
    """
    clean_text = _clean_text_for_speech(text)
    if not clean_text:
        return None

    try:
        tts = gTTS(text=clean_text, lang=lang, slow=False)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        return audio_buffer.getvalue()
    except Exception as e:
        logger.warning("Voice TTS synthesis unavailable or failed: %s", e)
        return None


if __name__ == "__main__":
    print("=== Testing Voice Handler (TTS) ===")
    sample = "Hello! I am your AI loan advisor. How can I assist you with your home or vehicle loan today?"
    audio_bytes = text_to_speech(sample)
    if audio_bytes:
        print(f"TTS generated successfully! Total audio byte size: {len(audio_bytes)} bytes.")
    else:
        print("TTS offline / graceful fallback returned None.")
    print("=== Voice Handler test complete ===")
