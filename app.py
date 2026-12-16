import os
import uuid
import gradio as gr
from orchestrator import format_report, run_orchestration


def run_lab(goal: str, max_steps: int, api_key: str, simulate_failure: bool) -> str:
    clean_goal = (goal or "").strip()
    if not clean_goal:
        return "Please enter a goal above and click **Run Orchestration**."
    run_id = f"LAB-{uuid.uuid4().hex[:6].upper()}"
    state = run_orchestration(
        run_id=run_id,
        goal=clean_goal,
        max_steps=int(max_steps),
        api_key=api_key,
        simulate_failure=simulate_failure,
    )
    return format_report(state)


with gr.Blocks(title="Agent Orchestration Lab") as demo:
    gr.Markdown(
        "# Agent Orchestration Lab\n"
        "A multi-step orchestration sandbox with Gemini LLM planning/review, "
        "step budgets, specialist workers, and error capture."
    )
    goal_box = gr.Textbox(
        label="Orchestration Goal",
        value="Multi-agent orchestration",
    )
    api_key_box = gr.Textbox(
        label="Optional Gemini API Key (leave blank for offline fallback)",
        type="password",
        placeholder="AIza...",
    )
    steps_slider = gr.Slider(
        minimum=1,
        maximum=6,
        value=4,
        step=1,
        label="Step Budget (try 1 to see budget_reached)",
    )
    fail_box = gr.Checkbox(
        value=False,
        label="Simulate Worker Timeout (tests error capture)",
    )
    run_btn = gr.Button("Run Orchestration", variant="primary")
    report_out = gr.Markdown()

    run_btn.click(
        fn=run_lab,
        inputs=[goal_box, steps_slider, api_key_box, fail_box],
        outputs=report_out,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
