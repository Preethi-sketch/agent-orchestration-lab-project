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

    try:
        prompt = (
            "You are a concise research assistant. Extract 2-3 clear, factual sentences "
            "that help complete this sub-task.\n"
            f"Sub-task: {cleaned}\n"
            f"Reference snippet (if available): {raw_source[:800] or 'None'}"
        )
        llm_text, model_used = ask_gemini(prompt, api_key=api_key)
        if llm_text:
            return llm_text, True, False, model_used
    except Exception:
        pass

    if raw_source:
        return raw_source[:500], False, False, "wikipedia_only"

    lower = cleaned.lower()
    for key, fact in FALLBACK_FACTS.items():
        if key in lower:
            return f"[Local Fallback] {fact}", False, True, "offline_fallback"

    return (
        f"[Local Fallback] Background context for '{cleaned}': break into concrete steps, "
        "verify requirements, and review edge cases before finalizing.",
        False,
        True,
        "offline_fallback",
    )


def executor_worker(
    goal: str,
    research_notes: list[str],
    api_key: str = "",
    simulate_failure: bool = False,
) -> tuple[str, bool, bool, str]:
    """Produces the complete finished deliverable. Returns (deliverable, used_llm, used_fallback, model_used)."""
    if simulate_failure:
        raise TimeoutError("Simulated timeout during executor_worker")

    context_block = "\n".join(f"- {item}" for item in research_notes) if research_notes else "- No prior research notes collected."

    try:
        prompt = (
            "You are an execution specialist. Produce a complete, practical, well-structured "
            "final deliverable in clean Markdown that directly fulfills the user's goal.\n"
            "Do not just summarize—write the actual plan, draft, guide, checklist, or solution.\n\n"
            f"User Goal: {goal}\n"
            f"Research Context:\n{context_block}"
        )
        llm_text, model_used = ask_gemini(prompt, api_key=api_key)
        if llm_text:
            return llm_text, True, False, model_used
    except Exception:
        pass

    # Deterministic structured deliverable fallback when offline or API key is missing/rate-limited
    lines = [
        f"# Deliverable: {goal}",
        "",
        "## 1. Objective & Scope",
        f"- **Target Goal:** {goal}",
        "- **Mode:** Offline / Fallback structured draft (add a `GEMINI_API_KEY` for full AI-generated prose).",
        "",
        "## 2. Key Reference Points Gathered",
    ]
    for item in research_notes:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## 3. Actionable Execution Checklist",
        "- [ ] Clarify the exact audience, format, and success criteria for this goal.",
        "- [ ] Draft the core sections or steps using the reference points above.",
        "- [ ] Review for clarity, accuracy, edge cases, and missing details.",
        "- [ ] Polish formatting and export/share the final version.",
    ])
    return "\n".join(lines), False, True, "offline_fallback"


def reviewer_worker(
    goal: str,
    deliverable: str,
    findings_count: int,
    errors_count: int,
    api_key: str = "",
) -> list[str]:
    notes: list[str] = []
    if not deliverable.strip():
        notes.append("Warning: No final deliverable was generated.")
        return notes

    notes.append(
        f"Reviewed deliverable ({len(deliverable.split())} words) with {findings_count} research item(s) for goal: '{goal}'."
    )
    if errors_count > 0:
        notes.append(f"Detected {errors_count} error(s) during execution; review the Error Log.")
    else:
        notes.append("Zero uncaught worker errors recorded.")

    try:
        prompt = (
            "You are a quality reviewer. In 1-2 short bullet points, note one strength and one "
            "improvement for this deliverable against the goal.\n"
            f"Goal: {goal}\n"
            f"Deliverable excerpt:\n{deliverable[:1200]}"
        )
        verdict, model_used = ask_gemini(prompt, api_key=api_key)
        if verdict:
            notes.append(f"LLM Reviewer ({model_used}): {verdict}")
    except Exception:
        pass

    return notes
