---
title: Data Analyst (ReAct Code Agent)
emoji: 🤔📊
colorFrom: yellow
colorTo: blue
sdk: docker
pinned: true
license: MIT License
short_description: An autonomous, session-isolated Business Intelligence and Data Analyst AI agent built with Llama (Llama-3.3-70B-Instruct)
---
###### The above yaml frontmatter is required for Hugging Face (HF) Spaces and acts as the Space's configuration file. If you don't plan to deploy to a HF Space you can delete. See [HF Spaces Configuration Refrence](https://huggingface.co/docs/hub/en/spaces-config-reference "https://huggingface.co/docs/hub/en/spaces-config-reference") for more info. For a running agent demo: [Data Analyst](https://dkondic-data-analyst.hf.space/ "https://dkondic-data-analyst.hf.space/").


# 📊 Data Analyst & BI AI Agent
### **ReAct Framework:** Though -> Action (Code) -> Observation -> Repeat 
> An autonomous, session-isolated Business Intelligence and Data Analyst AI agent built with **Llama (Llama-3.3-70B-Instruct)**, **smolagents (`CodeAgent`)**, **DuckDB**, and **Gradio**—featuring real-time step streaming, interactive charts, multi-format reports, file downloads, and a session isolated workspace directory. **ReAct (Reason + Act) Framework:** Though -> Action (Code) -> Observation -> Repeat
---

## ✨ Key Features

* **Session Isolation (`gr.State`):** Every browser tab gets an isolated `workspace/sessions/<session_id>/` directory (`data/`, `charts/`, `reports/`) and an independent `CodeAgent` state.
* **User Dataset Uploads:** Upload multiple `.csv`, `.parquet`, or `.json` files straight into your isolated session `data/` directory with live Upload Status indicator and an interactive Agent Workspace Directory.
* **Shared Reference Datasets:** Mounts `workspace/shared_data/` as read-only (`shared/`) so every session can query company-wide reference tables without modifying them.
* **Real-Time Streaming UI:** Streams model reasoning, generated Python code blocks, and execution logs live into Gradio via `stream_to_gradio` and `stream_outputs=True`.
* **DuckDB Profiling & Read-Only SQL:** Profiles schemas, row counts, and null rates (`profile_dataset`) and executes fast, read-only SQL queries (`run_sql`) over `.csv`, `.parquet`, and `.json` files.
* **Interactive & Static Charts:** Generates and auto-previews interactive **Plotly** / **Bokeh** (`.html`) charts alongside **Matplotlib** (`.png`) plots.
* **Multi-Format Reports & File Downloads:** Generates Markdown (`.md`), CSV (`.csv`), Excel workbooks (`.xlsx`), and PDF reports with embedded charts (`.pdf`), plus download any file within the session workspace.

---

## 🏗️ Project Structure

```text
Data_Analyst/
├── app.py                   # Gradio UI, event listeners, callback functions, & session lifecycle
├── agent/
│   ├── core.py              # CodeAgent and session workspace setup, model configuration, analyst instructions
│   └── tools.py             # Session-scoped DuckDB, file, & folder @tool factory
├── workspace/
│   ├── shared_data/         # Read-only reference datasets shared across all sessions
│   ├── sessions/            # Ephemeral per-session workspaces 
├── Dockerfile               # Python 3.12-slim-trixie image with headless Matplotlib (MPLBACKEND=Agg)
├── compose.yaml             # Docker Compose config with read-only shared_data mount
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .dockerignore            # Prevents leaking .env and local caches into Docker builds
└── .gitignore               # Ignores .env, virtual environments, and temporary session files
```

---

## 📋 Prerequisites

* **LLM API Token:** A Hugging Face token (`HF_TOKEN`). "This token need to be authorized 'Make calls to the serverless Inference Providers'. If the model is gated (like Llama-3 models), the token also needs 'Read access to contents of all public gated repos you can access'."
* **Option A (Recommended):** **Docker** & **Docker Compose** (Docker Desktop on Windows/Mac, or Docker Engine on Linux).
* **Option B (Local):** **Python 3.12+** (Python 3.12 recommended) and `pip`.

---

## 🚀 Quickstart

### 1. Configure Environment Variables
Clone the repository and create your `.env` file from the template:
```bash
cp .env.example .env
```

Edit `.env` with your credentials and preferences:
```env
HF_TOKEN=your_huggingface_token_here
```

### 2. Run with Docker Compose (Recommended)
Build and start the container:
```bash
docker compose up --build -d
```
Open **http://localhost:7860** in your browser.

*(Optional: Place any shared CSV, Parquet, or JSON reference files inside `workspace/shared_data/` on your host machine—they appear automatically under `shared/` in every session.)*

### 3. Run Locally (Without Docker)
Create a virtual environment, install dependencies, and launch Gradio:
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open **http://localhost:7860** in your browser.

---

## 🛠️ Available Agent Tools

All tools are dynamically bound to the active user's session workspace (`workspace/sessions/<session_id>/`) and block path traversal (`../`) outside permitted directories.

| Tool Name | Description | Access Scope |
| :--- | :--- | :--- |
| `profile_dataset` | Inspects row count, column types, null percentages, and sample rows via DuckDB | Read-only (`data/`, `shared/`) || `run_sql` | Executes read-only `SELECT`, `WITH`, `DESCRIBE`, or `SUMMARIZE` queries over files | Read-only (`data/`, `shared/`) |
| `list_workspace` | Displays a folder and file tree up to `max_depth` | Read-only (`workspace/`, `shared/`) |
| `read_file` | Reads paginated UTF-8 text lines with line numbers | Read-only (`workspace/`, `shared/`) |
| `write_file` | Creates or overwrites UTF-8 text files (`.md`, `.csv`, `.json`, `.py`) | Read/Write (session workspace only) |
| `append_file` | Appends UTF-8 text to the end of a file | Read/Write (session workspace only) |
| `replace_in_file` | Replaces an exact, unique text block inside a UTF-8 file | Read/Write (session workspace only) |
| `move_path` | Moves or renames files and folders | Read/Write (session workspace only) |
| `delete_file` | Deletes a single file | Read/Write (session workspace only) |
| `delete_directory` | Deletes an empty directory (or non-empty with `recursive=True`) | Read/Write (session workspace only) |

*(Note: Binary reports such as **`.xlsx`** and **`.pdf`** are generated directly by `CodeAgent` using `openpyxl` and `reportlab` inside `reports/`.)*

---

## 💬 Example Prompts

* *"List all datasets in my session workspace and the `shared/` folder, then profile each one."*
* *"Run a SQL query joining `data/sales.csv` with `shared/targets.parquet` by region and save an interactive Plotly bar chart to `charts/regional_performance.html`."*
* *"Create a static Matplotlib trend chart in `charts/monthly_trend.png` and compile an executive brief PDF with the chart embedded at `reports/executive_brief.pdf`."*
* *"Export a multi-tab Excel summary workbook to `reports/quarterly_breakdown.xlsx`."*

---



## ⚠️ Security & Deployment Notes

* **Secret Protection:** `.env` is excluded via `.dockerignore` (and `.gitignore`) and injected at runtime via `compose.yaml` (`env_file`), keeping API tokens out of built Docker image layers and remote repos.
* **Read-Only Shared Data:** `compose.yaml` mounts `./workspace/shared_data` with `:ro` so containers cannot modify host reference files. Agent tools are restricted from shared data access except read_only tools (profile_dataset, list_workspace, read_file).
