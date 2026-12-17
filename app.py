import os
import tempfile
import uuid
import gradio as gr
from orchestrator import format_report, run_orchestration


def run_lab(goal: str, max_steps: int, api_key: str, simulate_failure: bool):
    clean_goal = (goal or "").strip()
    if not clean_goal:
        msg = "Please enter a goal above and click **Run Orchestration**."
        return msg, msg, None

    run_id = f"LAB-{uuid.uuid4().hex[:6].upper()}"
    state = run_orchestration(
        run_id=run_id,
        goal=clean_goal,
        max_steps=int(max_steps),
        api_key=api_key,
        simulate_failure=simulate_failure,
    )
    report_md = format_report(state)

    tmp_dir = tempfile.mkdtemp(prefix="orch_lab_")
    file_path = os.path.join(tmp_dir, state.deliverable_filename)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(state.final_deliverable)

    return state.final_deliverable, report_md, file_path


with gr.Blocks(title="Agent Orchestration Lab") as demo:
    gr.Markdown(
        "# Agent Orchestration Lab\n"
        "Enter any goal—the **Planner**, **Researcher**, **Executor**, and **Reviewer** work together "
        "to produce a finished deliverable, a step-by-step telemetry report, and a downloadable `.md` file."
    )
    goal_box = gr.Textbox(
        label="Your Goal (any topic, plan, draft, or checklist)",
        placeholder="e.g., Create a 5-day study plan for Python beginners",
        value="Create a 5-day study plan for Python beginners",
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
        label="Step Budget (2 research steps + 1 executor step = 3 steps needed for full deliverable)",
    )
    fail_box = gr.Checkbox(
        value=False,
        label="Simulate Worker Timeout (tests error capture)",
    )
    run_btn = gr.Button("Run Orchestration", variant="primary")

    gr.Markdown("## Finished Deliverable")
    deliverable_out = gr.Markdown()
    download_file = gr.File(label="Download Deliverable (.md)")

    gr.Markdown("## Orchestration Telemetry & Review")
    report_out = gr.Markdown()

    run_btn.click(
        fn=run_lab,
        inputs=[goal_box, steps_slider, api_key_box, fail_box],
        outputs=[deliverable_out, report_out, download_file],
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
