"""Shared LLM helper so all modules call a single swappable provider.

Reads configuration from environment variables (loaded from `.env` if present):
- LLM_PROVIDER: defaults to "gemini"
- LLM_API_KEY: API key for the chosen provider (falls back to GEMINI_API_KEY for Gemini)
- LLM_MODEL: model identifier (e.g., "gemini-2.5-flash")

Never logs or exposes API keys.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()


def call_llm(prompt: str) -> str:
    """Send a plain-text prompt to the configured LLM and return its text reply."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()

    if provider == "gemini":
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Missing LLM_API_KEY (or GEMINI_API_KEY) in environment / .env."
            )
        if not model:
            raise RuntimeError("Missing LLM_MODEL in environment / .env.")

        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("LLM returned an empty response.")
        return text.strip()

    raise NotImplementedError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Supported providers: 'gemini'."
    )
