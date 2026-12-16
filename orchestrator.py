from __future__ import annotations

from llm_helper import ask_gemini
from schemas import LabRunState, OrchestrationError, WorkerOutput
from workers import research_worker, reviewer_worker


def build_plan(goal: str, api_key: str = "") -> tuple[list[str], str]:
    clean = goal.strip()
    try:
        prompt = (
            f"Break the research goal '{clean}' into exactly 3 short, distinct research sub-questions. "
            f"Return only 3 lines, one question per line, with no numbering or bullet symbols."
        )
        text, model_used = ask_gemini(prompt, api_key=api_key)
        lines = [line.strip("-•1234567890. \t") for line in text.splitlines() if line.strip()]
        if len(lines) >= 3:
            return [f"Research: {item}" for item in lines[:3]], model_used
    except Exception:
        pass

    return [
        f"Research: {clean}",
        f"Research: {clean} key concepts and architecture",
        f"Research: {clean} failure modes and best practices",
    ], "deterministic_planner"


def run_orchestration(
    run_id: str,
    goal: str,
    max_steps: int = 4,
    api_key: str = "",
    simulate_failure: bool = False,
) -> LabRunState:
    bounded_steps = max(1, min(int(max_steps), 8))
    plan, planner_mode = build_plan(goal, api_key=api_key)

    state = LabRunState(
        run_id=run_id,
        goal=goal.strip(),
        llm_mode=planner_mode,
        max_steps=bounded_steps,
        plan=plan,
    )

    for task in state.plan:
        if state.steps_used >= state.max_steps:
            state.status = "budget_reached"
            break

        state.steps_used += 1
        try:
            summary, used_llm, used_fallback, model_used = research_worker(
                task,
                api_key=api_key,
                simulate_failure=simulate_failure,
            )
            if used_llm:
                state.llm_mode = model_used
            state.worker_outputs.append(
                WorkerOutput(
                    worker_name="ResearchWorker",
                    task_name=task,
                    summary=summary,
                    used_llm=used_llm,
                    used_fallback=used_fallback,
                )
            )
        except Exception as exc:
            state.errors.append(
                OrchestrationError(
                    step=state.steps_used,
                    worker_name="ResearchWorker",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    state.quality_notes = reviewer_worker(
        goal=state.goal,
        summaries=[o.summary for o in state.worker_outputs],
        errors_count=len(state.errors),
        api_key=api_key,
    )

    if state.status != "budget_reached":
        state.status = "completed"

    return state


def format_report(state: LabRunState) -> str:
    lines = [
        f"## Agent Orchestration Lab Report: {state.goal}",
        f"- **Run ID:** `{state.run_id}`",
        f"- **Brain Mode:** `{state.llm_mode}`",
        f"- **Status:** `{state.status}`",
        f"- **Steps Used:** `{state.steps_used}/{state.max_steps}`",
        f"- **Errors Logged:** `{len(state.errors)}`",
        "",
        "### Worker Outputs",
    ]

    if not state.worker_outputs:
        lines.append("- No worker outputs recorded.")
    else:
        for idx, out in enumerate(state.worker_outputs, start=1):
            tag = " *(Gemini LLM)*" if out.used_llm else (" *(fallback)*" if out.used_fallback else "")
            lines.append(f"{idx}. **{out.worker_name}** — `{out.task_name}`{tag}")
            lines.append(f"   - {out.summary}")

    lines.extend(["", "### Reviewer Quality Checks"])
    for note in state.quality_notes:
        lines.append(f"- {note}")

    lines.extend(["", "### Error Log"])
    if not state.errors:
        lines.append("- No errors logged.")
    else:
        for err in state.errors:
            lines.append(f"- Step {err.step} (`{err.worker_name}` / `{err.error_type}`): {err.message}")

    return "\n".join(lines)
