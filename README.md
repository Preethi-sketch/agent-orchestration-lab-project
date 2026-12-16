# Agent Orchestration Lab

A multi-step agent orchestration sandbox built with Python, Pydantic, Google GenAI (`gemini-3.8-flash` with `gemini-3.5-flash-lite` and offline fallbacks), and Gradio.

## Key Features
- **Typed Run State (`schemas.py`):** Tracks goals, step budgets, worker outputs, quality review notes, and structured errors via `LabRunState`.
- **Dynamic Planning & Orchestration (`orchestrator.py`):** Decomposes a goal into sub-tasks, enforces a `max_steps` budget (`budget_reached`), and captures worker errors without crashing the run.
- **Specialist Workers (`workers.py` & `llm_helper.py`):** Fetches Wikipedia summaries, synthesizes findings with Gemini (falling back cleanly to `gemini-3.5-flash-lite`, Wikipedia-only, or offline facts when needed), and runs a reviewer pass.
- **Interactive Web UI (`app.py`):** Gradio interface supporting custom goals, optional API key input, step budget sliders, and simulated worker timeouts.
