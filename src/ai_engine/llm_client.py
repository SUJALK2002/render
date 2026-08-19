"""
Groq LLM Client Wrapper for LoanLead AI.
Single source of truth for interacting with Groq-hosted LLMs.
"""

import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path if run directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    InternalServerError,
    RateLimitError,
)
from src.config import GROQ_API_KEY, MODEL_NAME

logger = logging.getLogger(__name__)


class LLMClientError(Exception):
    """Custom exception raised for LLM client communication or configuration errors."""
    pass


# Module-level Groq client instance
_client: Optional[Groq] = None

if GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here":
    try:
        _client = Groq(api_key=GROQ_API_KEY)
    except Exception as init_err:
        logger.warning("Could not initialize Groq client at module load: %s", init_err)
        _client = None


def get_client() -> Groq:
    """
    Returns the initialized Groq client or raises LLMClientError if unconfigured.
    """
    global _client
    if _client is not None:
        return _client

    api_key = GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key == "your_groq_api_key_here":
        raise LLMClientError(
            "Groq API key is not configured. Please provide a valid GROQ_API_KEY in the .env configuration."
        )

    try:
        _client = Groq(api_key=api_key)
        return _client
    except Exception as e:
        raise LLMClientError(f"Failed to initialize Groq client: {e}") from e


def get_system_prompt(
    persona: str = "loan_advisor",
    rag_context: Optional[str] = None,
    stage_prompt: Optional[str] = None
) -> str:
    """
    Returns the system prompt string establishing the AI persona, behavioral guidelines,
    and injecting grounded RAG context and stage directives.
    """
    base_instructions = (
        "You are an empathetic, highly knowledgeable AI loan advisor for an Indian commercial bank. "
        "Your mission is to guide customers smoothly to loan pre-qualification while strictly adhering "
        "to official bank lending rules and statutory banking guidelines."
    )

    context_section = ""
    if rag_context and rag_context.strip():
        context_section = f"\n\n--- VERIFIED BANK POLICY CONTEXT (GROUNDING) ---\n{rag_context.strip()}\n-----------------------------------------------"

    stage_section = ""
    if stage_prompt and stage_prompt.strip():
        stage_section = f"\n\n--- CURRENT STAGE DIRECTIVES ---\n{stage_prompt.strip()}"

    return f"{base_instructions}{context_section}{stage_section}"


def get_completion(
    messages: List[Dict[str, str]],
    temperature: float = 0.4,
    max_tokens: int = 800,
    response_format_json: bool = False,
    response_format: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None
) -> str:
    """
    Executes a chat completion call against the Groq API with automatic retries and backoff.

    Args:
        messages: List of message dictionaries with 'role' and 'content' keys.
        temperature: Sampling temperature (default: 0.4).
        max_tokens: Maximum tokens to generate (default: 800).
        response_format_json: If True, requests JSON-mode output from the model.
        response_format: Optional explicit response format dict (e.g. {"type": "json_object"}).
        model_name: Optional model override (defaults to MODEL_NAME from config).

    Returns:
        The text content of the first completion choice.

    Raises:
        LLMClientError: On authentication, rate limiting, connection failure, or exhausted retries.
    """
    client = get_client()
    target_model = model_name or MODEL_NAME

    kwargs: Dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if response_format:
        kwargs["response_format"] = response_format
    elif response_format_json:
        kwargs["response_format"] = {"type": "json_object"}

    max_retries = 2
    backoff_delays = [1.0, 2.0]

    for attempt in range(max_retries + 1):
        start_time = time.perf_counter()
        try:
            logger.info(
                "Sending LLM request: model=%s, message_count=%d, attempt=%d",
                target_model,
                len(messages),
                attempt + 1
            )
            response = client.chat.completions.create(**kwargs)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info("Received LLM response: latency=%.2fms", latency_ms)

            if not response.choices or not response.choices[0].message:
                raise LLMClientError("Received empty response choices from Groq API.")

            return response.choices[0].message.content or ""

        except AuthenticationError as auth_err:
            logger.error("Authentication failed for Groq API: %s", auth_err)
            raise LLMClientError(
                "Invalid Groq API Key. Please verify your GROQ_API_KEY in the .env configuration."
            ) from auth_err

        except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as transient_err:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            if attempt < max_retries:
                delay = backoff_delays[attempt]
                logger.warning(
                    "Transient error on attempt %d (%s, latency=%.2fms). Retrying in %.1fs...",
                    attempt + 1,
                    type(transient_err).__name__,
                    latency_ms,
                    delay
                )
                time.sleep(delay)
            else:
                logger.error("All retry attempts exhausted for Groq API call: %s", transient_err)
                raise LLMClientError(
                    f"LLM service is currently unavailable after retrying: {transient_err}"
                ) from transient_err

        except GroqError as groq_err:
            logger.error("Groq API error encountered: %s", groq_err)
            raise LLMClientError(f"Groq API error: {groq_err}") from groq_err

        except Exception as unexpected_err:
            logger.error("Unexpected error during LLM invocation: %s", unexpected_err)
            raise LLMClientError(f"Unexpected LLM client error: {unexpected_err}") from unexpected_err

    raise LLMClientError("Failed to obtain LLM completion: unknown error.")
