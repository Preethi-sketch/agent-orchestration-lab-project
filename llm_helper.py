from __future__ import annotations

import os


def ask_gemini(prompt: str, api_key: str = "") -> tuple[str, str]:
    """
    Returns (response_text, model_used).
    Raises an exception only if an API key was provided and all models failed.
    """
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    key = (api_key or env_key).strip()
    if not key:
        print("[ask_gemini] No GEMINI_API_KEY found in argument or environment.", flush=True)
        return "", "offline_fallback"

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=15000),
    )
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]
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
            print(f"[ask_gemini] Model '{model_name}' failed: {type(exc).__name__}: {exc}", flush=True)

    if last_error:
        raise last_error
    return "", "offline_fallback"
