from __future__ import annotations

import re
from llm_helper import ask_gemini
from schemas import LabRunState, OrchestrationError, WorkerOutput
from workers import executor_worker, research_worker, reviewer_worker


def _slug_filename(goal: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", goal.strip().lower()).strip("-")
    return f"{(slug or 'deliverable')[:40]}.md"


def build_plan(goal: str, api_key: str = "") -> tuple[list[str], str]:
    clean = goal.strip()
    try:
        prompt = (
            f"Break the goal '{clean}' into 2 short research sub-questions to gather helpful context. "
            "Return only 2 lines, one question per line, with no numbering or bullets."
        )
        text, model_used = ask_gemini(prompt, api_key=api_key)
        lines = [line.strip("-•1234567890. \t") for line in text.splitlines() if line.strip()]
        if len(lines) >= 2:
            return [f"Research: {lines[0]}", f"Research: {lines[1]}"], model_used
    except Exception:
        pass

    return [
        f"Research: {clean} core concepts and key steps",
        f"Research: {clean} common pitfalls and best practices",
    ], "deterministic_planner"


def run_orchestration(
    run_id: str,
    goal: str,
    max_steps: int = 5,
    api_key: str = "",
    simulate_failure: bool = False,
) -> LabRunState:
    clean_goal = goal.strip()
    bounded_steps = max(1, min(int(max_steps), 8))
    plan, planner_mode = build_plan(clean_goal, api_key=api_key)

    state = LabRunState(
        run_id=run_id,
        goal=clean_goal,
        llm_mode=planner_mode,
        max_steps=bounded_steps,
        plan=plan,
        deliverable_filename=_slug_filename(clean_goal),
    )

    # 1. Research phase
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

    # 2. Execution phase (creates the actual deliverable)
    research_summaries = [o.summary for o in state.worker_outputs]
    if state.steps_used < state.max_steps:
        state.steps_used += 1
        try:
            deliverable, used_llm, used_fallback, model_used = executor_worker(
                goal=state.goal,
                research_notes=research_summaries,
                api_key=api_key,
                simulate_failure=simulate_failure,
            )
            if used_llm:
                state.llm_mode = model_used
            state.final_deliverable = deliverable
            state.worker_outputs.append(
                WorkerOutput(
                    worker_name="ExecutorWorker",
                    task_name=f"Build deliverable: {state.goal}",
                    summary=f"Generated {len(deliverable.split())}-word deliverable.",
                    used_llm=used_llm,
                    used_fallback=used_fallback,
                )
            )
        except Exception as exc:
            state.errors.append(
                OrchestrationError(
                    step=state.steps_used,
                    worker_name="ExecutorWorker",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            # Still provide a safe fallback deliverable so the user isn't left empty-handed
            state.final_deliverable, _, _, _ = executor_worker(
                goal=state.goal,
                research_notes=research_summaries,
                api_key="",
                simulate_failure=False,
            )
    else:
        state.status = "budget_reached"
        state.final_deliverable = (
            f"# Partial Run (`budget_reached`)\n\n"
            f"Step budget (`{state.max_steps}`) was reached before the **ExecutorWorker** could "
            f"write the full deliverable for **{state.goal}**. Increase the **Step Budget** slider and run again."
        )

    # 3. Reviewer pass
    state.quality_notes = reviewer_worker(
        goal=state.goal,
        deliverable=state.final_deliverable,
        findings_count=len(research_summaries),
        errors_count=len(state.errors),
        api_key=api_key,
    )

    if state.status != "budget_reached":
        state.status = "completed"

    return state


def format_report(state: LabRunState) -> str:
    lines = [
        f"## Orchestration Run Telemetry: {state.goal}",
        f"- **Run ID:** `{state.run_id}`",
        f"- **Brain Mode:** `{state.llm_mode}`",
        f"- **Status:** `{state.status}`",
        f"- **Steps Used:** `{state.steps_used}/{state.max_steps}`",
        f"- **Errors Logged:** `{len(state.errors)}`",
        "",
        "### Worker Steps",
    ]

    if not state.worker_outputs:
        lines.append("- No worker steps recorded.")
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
