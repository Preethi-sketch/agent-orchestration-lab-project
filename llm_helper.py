from __future__ import annotations

import os


def ask_gemini(prompt: str, api_key: str = "") -> tuple[str, str]:
    """
    Returns (response_text, model_used).
    Raises an exception only if an API key was provided and the call failed.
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
        http_options=types.HttpOptions(timeout=10000),
    )
    model_name = "gemini-3.5-flash-lite"
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=300,
                temperature=0.3,
            ),
        )
        text = (response.text or "").strip()
        if text:
            return text, model_name
    except Exception as exc:
        print(f"[ask_gemini] Model '{model_name}' failed: {type(exc).__name__}: {exc}", flush=True)
        raise

    return "", "offline_fallback"
