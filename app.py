import gradio as gr
from smolagents import CodeAgent, stream_to_gradio
from pathlib import Path
import shutil
from agent.tools import SESSIONS_DIR, BASE_WORKSPACE
from agent.core import init_agent
import os
import html


def upload_dataset(files: list[str] | None, session: Path | None):
    if not files:
        return "No files selected."
    if not session:
        return "Error: Active session not found."

    data_dir = Path(session) / "data"
    data_dir.mkdir(parents = True, exist_ok = True)
    saved = []
    for file_path in files:
        src = Path(file_path)
        dest = data_dir / src.name
        shutil.copy2(src, dest)
        saved.append(f"data/{src.name}")
    return f"Uploaded: {', '.join(saved)}"

def clear_file_explorer():
    return gr.FileExplorer(root_dir=SESSIONS_DIR/ "_empty")

def refresh_file_explorer(session: Path | None):
    session_dir = Path(session)
    session_dir.mkdir(parents=True, exist_ok=True)
    
    return gr.FileExplorer(
        root_dir=str(session_dir),
        glob="**/*",
        interactive=True,
    )

def on_select_files(selected_paths: str|list[str]):
    if not selected_paths:
        return gr.File(value=None, visible=False)
    
    # Filter out folders—only pass actual files to gr.File
    files = [p for p in selected_paths if Path(p).is_file()]
    
    if not files:
        return gr.File(value=None, visible=False)
        
    return gr.File(value=files, visible=True)

#Main function
def interact_with_agent(prompt: str, history: list[dict[str,any]|gr.ChatMessage], agent_state: CodeAgent, workspace_state: Path):
    # Enforce required prompt
    if not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    # Append user message to chat
    history.append(gr.ChatMessage(role="user", content=prompt))
    yield history, ""

    agent = agent_state

    step_num = 1
    is_streaming_step = False

    charts_dir = workspace_state / "charts"
    img_exts = (".png", ".jpg", ".jpeg")
    all_exts = img_exts + (".html",)

    seen_files = {
        str(charts_dir / f)
        for f in os.listdir(charts_dir)
        if f.lower().endswith(all_exts)
    }

    for msg in stream_to_gradio(
        agent,
        task=prompt,
        reset_agent_memory=True,
    ):
        if isinstance(msg, str):  # Token-streamed markdown from stream_to_gradio
            formatted_content = f"**Step {step_num}**\n\n{msg}"

            if not is_streaming_step:
                history.append(gr.ChatMessage(role="assistant", content=formatted_content))
                is_streaming_step = True
            else:
                history[-1].content = formatted_content

        elif isinstance(msg, gr.ChatMessage):
            history.append(msg)

            for f in sorted(os.listdir(charts_dir)):
                if f.lower().endswith(all_exts):
                    full_path = str(charts_dir / f)
                    if full_path not in seen_files:
                        seen_files.add(full_path)

                        if f.lower().endswith(img_exts):
                            content = gr.Image(value=full_path, type="filepath")
                        else:
                            raw_html = Path(full_path).read_text(encoding="utf-8")
                            iframe = (
                                f'<iframe srcdoc="{html.escape(raw_html)}" '
                                f'style="width:100%; height:500px; border:none;"></iframe>'
                            )
                            content = gr.HTML(iframe)

                        history.append(
                            gr.ChatMessage(
                                role="assistant",
                                content=content,
                            )
                        )

            # Increment step_num only when the step finishes (after tokens were streamed)
            if is_streaming_step:
                step_num += 1
                is_streaming_step = False

        yield history, ""



#Gradio blocks 
with gr.Blocks(title="Data Analyst") as demo:
    agent_state = gr.State()
    workspace_state = gr.State()
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("""# Data Analyst (ReAct Code Agent) 📊🤔 

            ## Who am I?

             An autonomous, session-isolated Business Intelligence and Data Analyst AI ReAct Code Agent.\
             **ReAct (Reason + Act) Framework:** Though -> Action (Code) -> Observation -> Repeat
             Built with **Llama (Llama-3.3-70B-Instruct)**, **smolagents (`CodeAgent`)**, **DuckDB**, and **Gradio**.\
             Featuring real-time step streaming, interactive charts, multi-format reports, file downloads, and a session isolated workspace directory.

            ## Instructions

            1. Drop or upload one or more .csv, .json, or .parquet.
            2. Ask a question or give it a task.
            3. **Watch the AI Agent think, act, and observe until final answer.**
            
            **In order to limit inference costs for a demo app, max_iterations has been set to 10 and reset_agent_memory=True.**
            """)
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                            label="Data Analyst Agent",
                            type="messages",
                            avatar_images=(
                                None,
                                "https://em-content.zobj.net/source/twitter/53/robot-face_1f916.png",
                            ),
                            height = 600
                        )
            with gr.Row():
                file_input = gr.File(
                    label="Upload Data Files (CSV, Parquet, or JSON Only)",
                    type="filepath",  # Passes the local file path string to Python
                    file_types=[".csv", ".parquet", ".json"],  # restrict extensions
                    file_count="multiple",
                    scale=2
                )

                upload_status = gr.Textbox(label="Upload Status", interactive=False, scale=1)
                
                textbox = gr.Textbox(
                    label="Question/Task",
                    placeholder="Ask a question or give a task...",
                    scale=3,
                )

            with gr.Row():
                session_files = gr.FileExplorer(label="Agent Workspace Directory (Check boxes to download files.)", root_dir=SESSIONS_DIR/ "_empty", interactive=True)

                # Renders a clean list with a download link next to every selected file
                download_list = gr.File(label="Selected Files", interactive=False, visible=False)

            session_files.change(
                fn=on_select_files,
                inputs=session_files,
                outputs=download_list
            )
            file_input.upload(
                    fn=upload_dataset,
                    inputs=[file_input, workspace_state],
                    outputs=[upload_status],
                    ).then(fn=clear_file_explorer, outputs=session_files
                    ).then(fn=refresh_file_explorer,inputs=workspace_state, outputs=session_files)
            
            submit_btn = gr.Button("Run Agent", variant="primary")

            # Wire both Enter key and Submit button
            textbox.submit(interact_with_agent, [textbox, chatbot, agent_state, workspace_state], [chatbot, textbox]
                        ).then(fn=clear_file_explorer, outputs=session_files
                                ).then(fn=refresh_file_explorer,inputs=workspace_state, outputs=session_files)
            submit_btn.click(interact_with_agent, [textbox, chatbot, agent_state, workspace_state], [chatbot, textbox]
                            ).then(fn=clear_file_explorer, outputs=session_files
                                    ).then(fn=refresh_file_explorer, inputs=workspace_state,outputs=session_files)

            demo.load(fn=init_agent, outputs = [workspace_state, agent_state]).then(fn=refresh_file_explorer, inputs=workspace_state, outputs=session_files)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", allowed_paths=[str(BASE_WORKSPACE)])
