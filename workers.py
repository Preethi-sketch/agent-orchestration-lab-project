from __future__ import annotations

import json
import urllib.parse
import urllib.request
from llm_helper import ask_gemini

FALLBACK_FACTS = {
    "orchestration": "Agent orchestration coordinates multiple steps, tools, and specialist workers with clear state, step budgets, and error recovery.",
    "guardrails": "Guardrails such as step limits, timeouts, and schema checks prevent runaway loops and silent failures.",
    "evaluation": "Evaluation tests whether an agent finishes reliably, handles errors gracefully, and meets quality rules.",
}


def _fetch_wiki_extract(topic: str, timeout: int = 6) -> str:
    encoded = urllib.parse.quote(topic.strip().replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    headers = {"User-Agent": "AgentOrchestrationLab/1.0 (learning-project@example.com)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("type") == "disambiguation":
        return ""
    return (data.get("extract") or "").strip()


def research_worker(
    sub_task: str,
    api_key: str = "",
    simulate_failure: bool = False,
) -> tuple[str, bool, bool, str]:
    """Returns (summary, used_llm, used_fallback, model_used)."""
    if simulate_failure:
        raise TimeoutError("Simulated tool timeout during research_worker")

    cleaned = sub_task.replace("Research:", "", 1).strip()
    raw_source = ""
    try:
        raw_source = _fetch_wiki_extract(cleaned)
    except Exception:
        raw_source = ""

    # Try Gemini synthesis first if an API key is available
    try:
        prompt = (
            f"You are a concise research assistant. Answer this sub-task in 2-3 clear sentences.\n"
            f"Sub-task: {cleaned}\n"
            f"Reference snippet (if available): {raw_source[:800] or 'None'}"
        )
        llm_text, model_used = ask_gemini(prompt, api_key=api_key)
        if llm_text:
            return llm_text, True, False, model_used
    except Exception:
        pass

    # Deterministic fallback when offline or without API key
    if raw_source:
        return raw_source[:500], False, False, "wikipedia_only"

    lower = cleaned.lower()
    for key, fact in FALLBACK_FACTS.items():
        if key in lower:
            return f"[Local Fallback] {fact}", False, True, "offline_fallback"

    return (
        f"[Local Fallback] No live summary found for '{cleaned}'; try adding a Gemini API key or simpler keywords.",
        False,
        True,
        "offline_fallback",
    )


def reviewer_worker(goal: str, summaries: list[str], errors_count: int, api_key: str = "") -> list[str]:
    notes: list[str] = []
    if not summaries:
        notes.append("Warning: No research findings were collected before finishing.")
        return notes

    notes.append(f"Verified {len(summaries)} worker finding(s) for goal: '{goal}'.")
    if errors_count > 0:
        notes.append(f"Detected {errors_count} error(s) during execution; check the Error Log.")
    else:
        notes.append("Zero uncaught worker errors recorded.")

    try:
        joined = "\n- ".join(summaries[:4])
        prompt = (
            f"You are a strict quality reviewer. In ONE short sentence, assess whether these notes "
            f"adequately answer the goal '{goal}':\n- {joined}"
        )
        verdict, model_used = ask_gemini(prompt, api_key=api_key)
        if verdict:
            notes.append(f"LLM Reviewer ({model_used}): {verdict}")
    except Exception:
        pass

    return notes
