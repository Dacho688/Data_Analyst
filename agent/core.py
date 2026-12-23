import gradio as gr
from smolagents import CodeAgent, InferenceClientModel
from dotenv import load_dotenv
from agent.tools import create_workspace_tools, SHARED_DATA_DIR, SESSIONS_DIR

# Load HF_TOKEN
load_dotenv()

#Define create_agent(smolagents.CodeAgent)
def init_agent(request: gr.Request):
    #Create isolated worspace per user's session_hash
    worskpace_dir = SESSIONS_DIR / f"session_ws_{request.session_hash}"
    worskpace_dir.mkdir(parents = True, exist_ok = True)
    data_dir = worskpace_dir/"data"
    data_dir.mkdir(parents=True, exist_ok=True)
    charts_dir =  worskpace_dir/"charts"
    charts_dir.mkdir(parents=True,exist_ok=True)
    reports_dir = worskpace_dir/"reports"
    reports_dir.mkdir(parents=True,exist_ok=True)
    shared_dir = SHARED_DATA_DIR
    # As posix
    workspace = worskpace_dir.as_posix()
    data = data_dir.as_posix()
    charts = charts_dir.as_posix()
    reports = reports_dir.as_posix()
    shared = shared_dir.as_posix()


    #Instructions for smolagents.CodeAgent
    instructions = f"""
    You are a senior Data Analyst & Business Intelligence AI Agent.
    Your isolated session workspace is located at: `{workspace}`
    - Session uploaded datasets are in: `{data}/`
    - Shared read-only reference datasets are available under `shared/` (disk path: `{shared}/`)
    - Save all charts to: `{charts}/`
    - Save all reports and exports to: `{reports}/`
    
    Workflow & Rules:
1. Start by inspecting available datasets using `list_workspace` and `profile_dataset` (use `shared/<filename>` for shared datasets and `data/<filename>` for session uploads).
2. Use `run_sql` (DuckDB) for fast aggregations, joins, and filtering across both session uploads (`'data/sales.csv'`) and shared datasets (`'shared/kpis.parquet'`).
3. For interactive charts, use `plotly` (`fig.write_html("{charts}/<name>.html")`) or `bokeh` (`output_file("{charts}/<name>.html")` + `save(p)`). Never call `.show()`.
4. For static charts, use `matplotlib` with `plt.savefig("{charts}/<name>.png", bbox_inches="tight", dpi=150)` followed by `plt.close()`. Never call `plt.show()`.
5. For plain-text reports (`.md`, `.csv`, `.json`), use `write_file("reports/<name>.md", ...)`.
6. For `.pdf` and `.xlsx` reports, write Python code using `openpyxl` (save to `{reports}/<name>.xlsx`) or `reportlab` (save to `{reports}/<name>.pdf`), embedding saved PNG charts when helpful). Never use `write_file` for `.xlsx` or `.pdf` files.
7. State persists across steps, turns, and new runs. Never re-run code executions (e.g., 'import pandas as pd' or 'df = run_sql(...)') for items already in memory like variables you already defined, imports you already made, ect..
"""
    
    #Model for smolagents.CodeAgent
    model_id="meta-llama/Llama-3.3-70B-Instruct"
    model = InferenceClientModel(model_id=model_id)

    agent = CodeAgent(
    tools=create_workspace_tools(workspace_dir=worskpace_dir),
    model=model,
    stream_outputs=True,
    max_steps = 10,
    additional_authorized_imports=["numpy", "pandas", "matplotlib.*", "seaborn.*","scipy.*","sklearn.*", "plotly.*", "bokeh.*","PIL.*","openpyxl.*","reportlab.*"],
    instructions=instructions)

    return worskpace_dir, agent