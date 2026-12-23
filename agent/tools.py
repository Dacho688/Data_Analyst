import os
import shutil
import time
import uuid
from pathlib import Path
import duckdb
from smolagents import tool
import pandas as pd
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_WORKSPACE = (PROJECT_ROOT / "workspace").resolve()
SESSIONS_DIR = BASE_WORKSPACE / "sessions"
SHARED_DATA_DIR = (BASE_WORKSPACE / "shared_data").resolve()

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
SHARED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def create_workspace_tools(workspace_dir: Path) -> list:
    workspace = workspace_dir.resolve()

    def _resolve(
        filepath: str,
        allow_root: bool = False,
        allow_shared: bool = False,
    ) -> Path | None:
        clean_path = filepath.lstrip("/\\")

        if allow_shared and (
            clean_path == "shared"
            or clean_path.startswith("shared/")
            or clean_path.startswith("shared\\")
        ):
            rel = clean_path[6:].lstrip("/\\")
            target = (SHARED_DATA_DIR / rel).resolve()
            if target == SHARED_DATA_DIR or SHARED_DATA_DIR in target.parents:
                return target
            return None

        target = (workspace / clean_path).resolve()
        if allow_root and target == workspace:
            return target
        if workspace in target.parents:
            return target
        return None

    @tool
    def profile_dataset(filepath: str, sample_rows: int = 5) -> str:
        """
        Profiles a CSV, Parquet, or JSON dataset inside the session workspace or shared/ folder.

        Args:
            filepath: Relative path to the dataset (e.g., "data/sales.csv" or "shared/kpis.parquet").
            sample_rows: Number of sample rows to return (1 to 20).
        """
        target = _resolve(filepath, allow_shared=True)
        if target is None:
            return "Error: Path must be inside the session workspace or shared/."
        if not target.is_file():
            return f"Error: Dataset '{filepath}' does not exist."

        posix_path = target.as_posix().replace("'", "''")
        ext = target.suffix.lower()
        if ext == ".csv":
            relation_sql = f"read_csv_auto('{posix_path}')"
        elif ext == ".parquet":
            relation_sql = f"read_parquet('{posix_path}')"
        elif ext in (".json", ".ndjson", ".jsonl"):
            relation_sql = f"read_json_auto('{posix_path}')"
        else:
            return f"Error: Unsupported extension '{ext}'. Use .csv, .parquet, or .json."

        try:
            with duckdb.connect(":memory:") as con:
                row_count = con.execute(f"SELECT COUNT(*) FROM {relation_sql}").fetchone()[0]
                schema_rows = con.execute(f"DESCRIBE SELECT * FROM {relation_sql}").fetchall()

                col_lines = []
                for col_info in schema_rows:
                    col_name, col_type = col_info[0], col_info[1]
                    quoted_col = '"' + col_name.replace('"', '""') + '"'
                    null_count = con.execute(
                        f"SELECT COUNT(*) FROM {relation_sql} WHERE {quoted_col} IS NULL"
                    ).fetchone()[0]
                    null_pct = (null_count / row_count * 100) if row_count else 0.0
                    col_lines.append(f"- {col_name} ({col_type}): {null_count} nulls ({null_pct:.1f}%)")

                sample_df = con.execute(
                    f"SELECT * FROM {relation_sql} LIMIT {max(1, min(sample_rows, 20))}"
                ).fetchdf()

            return (
                f"Dataset: {filepath}\n"
                f"Row Count: {row_count}\n\n"
                f"Columns:\n" + "\n".join(col_lines) + "\n\n"
                f"Sample Rows:\n{sample_df.to_string(index=False)}"
            )
        except Exception as e:
            return f"Error profiling dataset: {str(e)}"

    @tool
    def run_sql(query: str) -> pd.DataFrame:
        """
        Runs a read-only DuckDB SQL query over files in the session workspace and shared_data/.

        Args:
            query: Read-only SELECT, WITH, DESCRIBE, or SUMMARIZE SQL query (e.g., "SELECT * FROM 'data.csv';" or "SELECT * FROM read_csv('data.csv', delim = ',', header = true);").
              Returns a pandas dataframe. 
        """
        stripped = query.strip().lstrip("(").upper()
        if not (
            stripped.startswith("SELECT")
            or stripped.startswith("WITH")
            or stripped.startswith("DESCRIBE")
            or stripped.startswith("SUMMARIZE")
        ):
            return "Error: Only read-only SELECT, WITH, DESCRIBE, or SUMMARIZE queries are allowed."

        forbidden = (
            "COPY ",
            "ATTACH ",
            "DETACH ",
            "INSTALL ",
            "LOAD ",
            "EXPORT ",
            "IMPORT ",
            "CREATE ",
            "DROP ",
            "INSERT ",
            "UPDATE ",
            "DELETE ",
        )
        if any(kw in stripped for kw in forbidden):
            return "Error: Write or system SQL statements are blocked."

        try:
            with duckdb.connect(":memory:") as con:
                ws_sql = workspace.as_posix().replace("'", "''")
                shared_sql = SHARED_DATA_DIR.as_posix().replace("'", "''")
                con.execute(f"SET file_search_path = '{ws_sql},{shared_sql}'")
                # Rewrite 'shared/...' or "shared/..." to the real disk path
                resolved_query = re.sub(
                    r"""(['"])shared[/\\]""",
                    lambda m: f"{m.group(1)}{shared_sql}/",
                    query,
                )

                df = con.execute(resolved_query).fetchdf()
            if df.empty:
                return "(Query returned 0 rows)"
            else:
                return df
        except Exception as e:
            return f"SQL Error: {str(e)}"

    @tool
    def list_workspace(subdir: str = "", max_depth: int = 3) -> str:
        """
        Lists folders and files inside the session workspace or shared/ directory.

        Args:
            subdir: Optional subfolder path (e.g., "data", "charts", or "shared").
            max_depth: Maximum folder depth to display (1 to 5).
        """
        max_depth = max(1, min(max_depth, 5))
        target = _resolve(subdir, allow_root=True, allow_shared=True)
        if target is None:
            return "Error: Path must be inside the session workspace or shared/."
        if not target.exists() or not target.is_dir():
            return f"Error: Directory '{subdir}' not found."

        is_shared_target = target == SHARED_DATA_DIR or SHARED_DATA_DIR in target.parents
        if target == workspace:
            root_label = "workspace/"
        elif target == SHARED_DATA_DIR:
            root_label = "shared/ (read-only)"
        elif is_shared_target:
            root_label = f"shared/{target.relative_to(SHARED_DATA_DIR).as_posix()}/"
        else:
            root_label = f"{target.relative_to(workspace).as_posix()}/"

        lines = [root_label]

        def _walk(current_dir: Path, prefix: str, depth: int):
            if depth > max_depth:
                return
            entries = sorted(
                [p for p in current_dir.iterdir() if p.name != ".gitkeep"],
                key=lambda p: (p.is_file(), p.name.lower()),
            )
            for idx, entry in enumerate(entries):
                is_last = idx == len(entries) - 1
                connector = "└── " if is_last else "├── "
                if entry.is_dir():
                    lines.append(f"{prefix}{connector}{entry.name}/")
                    extension = "    " if is_last else "│   "
                    _walk(entry, prefix + extension, depth + 1)
                else:
                    lines.append(f"{prefix}{connector}{entry.name}")

        if target == workspace and SHARED_DATA_DIR.exists():
            shared_entries = [p for p in SHARED_DATA_DIR.iterdir() if p.name != ".gitkeep"]
            if shared_entries:
                lines.append("├── shared/ (read-only)")
                _walk(SHARED_DATA_DIR, "│   ", 2)

        _walk(target, "", 1)
        return "\n".join(lines) if len(lines) > 1 else "(Workspace is empty)"

    @tool
    def read_file(filepath: str, start_line: int = 1, max_lines: int = 200) -> str:
        """
        Reads lines from a UTF-8 text file inside the session workspace or shared/ folder.

        Args:
            filepath: Relative path to the file.
            start_line: 1-based starting line number.
            max_lines: Maximum lines to return (1 to 500).
        """
        max_lines = max(1, min(max_lines, 500))
        target = _resolve(filepath, allow_shared=True)
        if target is None:
            return "Error: Path must be inside the session workspace or shared/."
        if not target.exists():
            return f"Error: File '{filepath}' does not exist."
        if target.is_dir():
            return f"Error: '{filepath}' is a directory, not a file."

        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            return f"Error: '{filepath}' is a binary file and cannot be read as text."

        total_lines = len(lines)
        if total_lines == 0:
            return "(File is empty)"

        start_idx = max(0, start_line - 1)
        end_idx = start_idx + max_lines
        selected = lines[start_idx:end_idx]

        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start_idx + 1)]
        output = "\n".join(numbered)

        if end_idx < total_lines:
            output += (
                f"\n\n... [Showing lines {start_idx + 1}-{min(end_idx, total_lines)} "
                f"of {total_lines}. Call read_file with start_line={end_idx + 1} to read more.]"
            )
        return output

    @tool
    def write_file(filepath: str, content: str) -> str:
        """
        Writes UTF-8 text to a file inside the session workspace, creating parent folders if needed.

        Args:
            filepath: Relative path inside workspace.
            content: UTF-8 text content.
        """
        target = _resolve(filepath)
        if target is None:
            return "Error: Path must be inside the session workspace (shared/ is read-only)."
        if target.is_dir():
            return f"Error: '{filepath}' is an existing directory, not a file."

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote to {filepath}"

    @tool
    def append_file(filepath: str, content: str) -> str:
        """
        Appends UTF-8 text to a file inside the session workspace.

        Args:
            filepath: Relative path inside workspace.
            content: Text content to append.
        """
        target = _resolve(filepath)
        if target is None:
            return "Error: Path must be inside the session workspace (shared/ is read-only)."
        if target.is_dir():
            return f"Error: '{filepath}' is an existing directory, not a file."

        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully appended to {filepath}"

    @tool
    def replace_in_file(filepath: str, old_text: str, new_text: str) -> str:
        """
        Replaces a unique exact text match inside a UTF-8 file in the session workspace.

        Args:
            filepath: Relative path inside workspace.
            old_text: Exact text to find.
            new_text: Replacement text.
        """
        target = _resolve(filepath)
        if target is None:
            return "Error: Path must be inside the session workspace (shared/ is read-only)."
        if not target.exists():
            return f"Error: File '{filepath}' does not exist."
        if target.is_dir():
            return f"Error: '{filepath}' is a directory, not a file."

        try:
            current = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: '{filepath}' is a binary file and cannot be edited as text."

        count = current.count(old_text)
        if count == 0:
            return "Error: 'old_text' was not found in the file."
        if count > 1:
            return f"Error: 'old_text' matched {count} times. Provide more surrounding context."

        target.write_text(current.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Successfully updated {filepath}"

    @tool
    def move_path(src: str, dest: str, overwrite: bool = False) -> str:
        """
        Moves or renames a file or directory inside the session workspace.

        Args:
            src: Relative source path.
            dest: Relative destination path.
            overwrite: Overwrite destination if it already exists.
        """
        src_target = _resolve(src)
        dest_target = _resolve(dest)
        if src_target is None or dest_target is None:
            return "Error: Both source and destination must be inside the session workspace."
        if not src_target.exists():
            return f"Error: Source '{src}' does not exist."
        if src_target.is_dir() and src_target in dest_target.parents:
            return "Error: Cannot move a directory into itself."
        if dest_target.exists():
            if not overwrite:
                return f"Error: Destination '{dest}' already exists and overwrite=False."
            if dest_target.is_dir():
                shutil.rmtree(dest_target)
            else:
                dest_target.unlink()

        dest_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_target), str(dest_target))
        return f"Successfully moved '{src}' to '{dest}'"

    @tool
    def delete_file(filepath: str) -> str:
        """
        Deletes a single file inside the session workspace.

        Args:
            filepath: Relative path to delete.
        """
        target = _resolve(filepath)
        if target is None:
            return "Error: Path must be inside the session workspace (shared/ is read-only)."
        if not target.exists():
            return f"Error: File '{filepath}' does not exist."
        if target.is_dir():
            return f"Error: '{filepath}' is a directory, not a file."

        target.unlink()
        return f"Successfully deleted {filepath}"

    @tool
    def delete_directory(dirpath: str, recursive: bool = False) -> str:
        """
        Deletes a directory inside the session workspace.

        Args:
            dirpath: Relative directory path.
            recursive: Must be True to delete non-empty directories.
        """
        target = _resolve(dirpath)
        if target is None:
            return "Error: Path must be inside the session workspace (shared/ is read-only)."
        if not target.exists():
            return f"Error: Directory '{dirpath}' does not exist."
        if not target.is_dir():
            return f"Error: '{dirpath}' is a file, not a directory."

        if any(target.iterdir()):
            if not recursive:
                return f"Error: Directory '{dirpath}' is not empty. Pass recursive=True to delete it."
            shutil.rmtree(target)
        else:
            target.rmdir()
        return f"Successfully deleted directory '{dirpath}'"

    return [
        profile_dataset,
        run_sql,
        list_workspace,
        read_file,
        write_file,
        append_file,
        replace_in_file,
        move_path,
        delete_file,
        delete_directory,
    ]
