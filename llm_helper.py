from __future__ import annotations

import os


def ask_gemini(prompt: str, api_key: str = "") -> tuple[str, str]:
    """
    Returns (response_text, model_used).
    Raises an exception only if an API key was provided and all models failed.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return "", "offline_fallback"

    from google import genai

    client = genai.Client(api_key=key)
    models_to_try = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    last_error: Exception | None = None

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = (response.text or "").strip()
            if text:
                return text, model_name
        except Exception as exc:
            last_error = exc

    if last_error:
        raise last_error
    return "", "offline_fallback"
