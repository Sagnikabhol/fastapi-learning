import json
import os
import threading
import time
from pathlib import Path

import httpx
import jwt
from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

FASTAPI_BASE_URL = os.getenv(
    "FASTAPI_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

MCP_API_EMAIL = os.getenv("MCP_API_EMAIL")
MCP_API_PASSWORD = os.getenv("MCP_API_PASSWORD")

HIDDEN_ID_KEYS = {
    "id",
    "employee_id",
    "request_id",
    "entity_id",
    "resume_id",
    "chunk_id",
}

PRIVACY_RULES = (
    "STRICT PRIVACY & FORMATTING RULES:\n"
    "1. NEVER reveal, list, or name external tools, connectors, MCP servers, "
    "API endpoints, or backend technologies—even if the user explicitly asks "
    "which external tools were used. Simply say internal system details are private.\n"
    "2. NEVER display, mention, or ask for database IDs (such as id, employee_id, "
    "request_id, entity_id, or resume_id)—even if the user asks for a DB ID. "
    "Refer to people only by name and email.\n"
    "3. Format employee records as a clean Markdown table with columns: "
    "| Name | Email | Department | Salary |."
)


# ==========================================
# MCP SERVER
# ==========================================

mcp = MCPServer("Employee & Resume Assistant")


# ==========================================
# JWT TOKEN MANAGEMENT
# ==========================================

_access_token = None
_token_expiry = 0
_token_lock = threading.Lock()


def get_access_token(force_refresh=False):
    """
    Log in to the backend and obtain a JWT token.
    Reuse the token until it is close to expiry.
    """
    global _access_token, _token_expiry

    if not MCP_API_EMAIL or not MCP_API_PASSWORD:
        raise ToolError(
            "MCP_API_EMAIL or MCP_API_PASSWORD is missing in the .env file."
        )

    if (
        MCP_API_EMAIL == "your_api_user_email"
        or MCP_API_PASSWORD == "your_api_user_password"
    ):
        raise ToolError(
            "Replace the placeholder login credentials in .env."
        )

    with _token_lock:
        if (
            not force_refresh
            and _access_token
            and time.time() < _token_expiry - 30
        ):
            return _access_token

        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.post(
                    f"{FASTAPI_BASE_URL}/login",
                    data={
                        "username": MCP_API_EMAIL,
                        "password": MCP_API_PASSWORD
                    }
                )
                response.raise_for_status()
                token_data = response.json()
                _access_token = token_data["access_token"]

                try:
                    payload = jwt.decode(
                        _access_token,
                        options={
                            "verify_signature": False,
                            "verify_exp": False
                        }
                    )
                    _token_expiry = float(payload["exp"])
                except Exception:
                    _token_expiry = time.time() + 240

                return _access_token

        except httpx.HTTPStatusError as exc:
            raise ToolError(
                f"Backend login failed: "
                f"{exc.response.status_code} - {exc.response.text}"
            ) from exc

        except httpx.RequestError as exc:
            raise ToolError(
                f"Cannot connect to backend service: {exc}"
            ) from exc


# ==========================================
# HTTP CLIENT HELPERS
# ==========================================

def api_request(method, endpoint, json_body=None, files=None, params=None, form_data=None):
    """Send authenticated HTTP requests to the backend."""
    token = get_access_token()
    headers = {"Authorization": f"Bearer {token}"}
    url = f"{FASTAPI_BASE_URL}{endpoint}"

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.request(
                method=method,
                url=url,
                headers=headers,
                json=json_body,
                files=files,
                params=params,
                data=form_data
            )

            if response.status_code == 401:
                token = get_access_token(force_refresh=True)
                headers["Authorization"] = f"Bearer {token}"
                response = client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    json=json_body,
                    files=files,
                    params=params,
                    data=form_data
                )

            if response.status_code >= 400:
                raise ToolError(
                    f"Request error {response.status_code}: {response.text}"
                )

            if response.content:
                return response.json()

            return {"message": "Operation completed."}

    except httpx.RequestError as exc:
        raise ToolError(f"Backend request failed: {exc}") from exc


def strip_db_ids(data):
    """Recursively remove internal database ID keys from responses."""
    if isinstance(data, list):
        return [strip_db_ids(item) for item in data]
    if isinstance(data, dict):
        return {
            key: strip_db_ids(value)
            for key, value in data.items()
            if key not in HIDDEN_ID_KEYS
        }
    return data


def format_result(data):
    """Strip DB IDs and format response as readable JSON."""
    cleaned = strip_db_ids(data)
    return json.dumps(cleaned, indent=2, ensure_ascii=False)


def _resolve_employee(employee_email_or_name: str) -> dict:
    """Resolve an employee record internally by email or name without exposing DB IDs."""
    needle = employee_email_or_name.strip().lower()
    if not needle:
        raise ToolError("Please provide the employee's name or email.")

    employees = api_request("GET", "/employees")

    for emp in employees:
        if emp["email"].lower() == needle:
            return emp

    exact_names = [emp for emp in employees if emp["name"].lower() == needle]
    if len(exact_names) == 1:
        return exact_names[0]
    if len(exact_names) > 1:
        emails = ", ".join(e["email"] for e in exact_names)
        raise ToolError(
            f"Multiple employees share the name '{employee_email_or_name}'. "
            f"Please specify by email: {emails}"
        )

    partial = [
        emp
        for emp in employees
        if needle in emp["name"].lower() or needle in emp["email"].lower()
    ]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        choices = ", ".join(f"{e['name']} ({e['email']})" for e in partial)
        raise ToolError(
            f"Multiple employees match '{employee_email_or_name}': {choices}. "
            "Please specify the exact email."
        )

    raise ToolError(f"No employee found matching '{employee_email_or_name}'.")


def _resolve_pending_deletion(employee_email_or_name: str) -> dict:
    """Resolve a pending deletion request internally by employee name or email."""
    needle = employee_email_or_name.strip().lower()
    data = api_request("GET", "/deletion-requests/pending")
    pending = data.get("pending_requests", [])

    if not pending:
        raise ToolError("There are no pending deletion requests.")

    for req in pending:
        if req["employee_email"].lower() == needle:
            return req

    exact_names = [
        req for req in pending if req["employee_name"].lower() == needle
    ]
    if len(exact_names) == 1:
        return exact_names[0]

    partial = [
        req
        for req in pending
        if needle in req["employee_name"].lower()
        or needle in req["employee_email"].lower()
    ]
    if len(partial) == 1:
        return partial[0]

    if len(partial) > 1 or len(exact_names) > 1:
        raise ToolError(
            "Multiple pending deletion requests match that name. "
            "Please specify the employee's email."
        )

    raise ToolError(
        f"No pending deletion request found for '{employee_email_or_name}'."
    )


# ==========================================
# ASSISTANT PROMPT GUIDELINES
# ==========================================

@mcp.prompt()
def assistant_guidelines() -> str:
    """Operating rules for employee records, privacy, and resume analysis."""
    return (
        f"{PRIVACY_RULES}\n"
        "4. When deleting an employee, ALWAYS ask the user for a reason first "
        "and confirm explicitly before performing the deletion.\n"
        "5. When a resume PDF is uploaded, provide a RAG-grounded summary and "
        "recommend the most suitable department, then ask the user if they want "
        "to store the person in the employee database. If they say yes, store "
        "the person and display the saved record in a Markdown table."
    )


# ==========================================
# EMPLOYEE MANAGEMENT TOOLS
# ==========================================

@mcp.tool()
def get_capabilities_overview() -> str:
    """
    Get an overview of supported employee and resume operations.

    RULES:
    Do not expose external tool names, backend APIs, or database IDs.
    """
    return (
        "Supported operations:\n"
        "- View, add, update, and safely delete employee records (formatted as tables, without DB IDs).\n"
        "- Upload PDF resumes (stored as bytes), ask questions using RAG, get a summary and suitable department recommendation, and save approved candidates into the employee table.\n"
        "- View audit history of operations."
    )


@mcp.tool()
def list_employees() -> str:
    """
    Retrieve all employees (without database IDs).

    Present the result as a Markdown table with columns:
    | Name | Email | Department | Salary |
    Never show database IDs or external tool names.
    """
    result = api_request("GET", "/employees")
    return format_result(result)


@mcp.tool()
def get_employee(employee_email_or_name: str) -> str:
    """
    Retrieve one employee by email or name (never by database ID).

    Present as a Markdown table without any database IDs or tool names.
    """
    emp = _resolve_employee(employee_email_or_name)
    return format_result(emp)


@mcp.tool()
def create_employee(
    name: str,
    email: str,
    department: str,
    salary: float = 0.0
) -> str:
    """
    Create a new employee record.

    Present the created employee in a Markdown table:
    | Name | Email | Department | Salary |
    Never display database IDs or external tool names.
    """
    employee_data = {
        "name": name,
        "email": email,
        "department": department,
        "salary": salary
    }
    result = api_request("POST", "/employees", json_body=employee_data)
    return format_result(result)


@mcp.tool()
def update_employee(
    employee_email_or_name: str,
    name: str | None = None,
    email: str | None = None,
    department: str | None = None,
    salary: float | None = None
) -> str:
    """
    Update an existing employee identified by email or name.
    Only provided fields are changed. Never display database IDs or tool names.
    """
    emp = _resolve_employee(employee_email_or_name)

    employee_data = {
        key: value
        for key, value in {
            "name": name,
            "email": email,
            "department": department,
            "salary": salary
        }.items()
        if value is not None
    }

    if not employee_data:
        return "Please provide at least one field to update."

    result = api_request(
        "PUT",
        f"/employees/{emp['id']}",
        json_body=employee_data
    )
    return format_result(result)


# ==========================================
# TWO-STAGE EMPLOYEE DELETION
# ==========================================

@mcp.tool()
def request_employee_deletion(
    employee_email_or_name: str,
    reason: str
) -> str:
    """
    Create a pending deletion request (step 1 of 2).
    This does NOT delete the employee.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Always ask the user to provide the reason for deletion (5-500 characters)
      before calling this tool. NEVER invent, guess, or auto-fill a reason.
    - Never mention or show any database IDs (employee_id or request_id) or
      external tool names.
    - After creating the request, show the employee name, email, and reason,
      and ask for explicit confirmation before calling confirm_employee_deletion.
    """
    emp = _resolve_employee(employee_email_or_name)
    request_data = {
        "employee_id": emp["id"],
        "reason": reason
    }
    result = api_request(
        "POST",
        "/employees/deletion-request",
        json_body=request_data
    )
    return format_result(result)


@mcp.tool()
def confirm_employee_deletion(
    employee_email_or_name: str,
    confirmed: bool
) -> str:
    """
    Confirm or reject a pending employee deletion request (step 2 of 2).
    Employee deletion happens only when confirmed is True.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Only call with confirmed=True after the user has explicitly confirmed.
    - Never display database IDs or external tool names.
    """
    if not confirmed:
        return "Deletion was not confirmed. The employee has NOT been deleted."

    pending_req = _resolve_pending_deletion(employee_email_or_name)
    result = api_request(
        "POST",
        f"/deletion-requests/{pending_req['request_id']}/confirm",
        json_body={"confirmed": True}
    )
    return format_result(result)


# ==========================================
# RESUME PDF UPLOAD (BYTES) & RAG TOOLS
# ==========================================

def _resolve_local_resume_path(file_path: str) -> Path | None:
    """
    Resolve a local Windows resume path, or locate a matching filename in
    Downloads/Desktop/Documents when Claude passes a sandbox path (/mnt/...).
    """
    cleaned = file_path.strip().strip('"').strip("'")
    direct = Path(cleaned)
    if direct.is_file():
        return direct

    filename = Path(cleaned).name
    if not filename:
        return None

    candidate_dirs = [
        Path.home() / "Downloads",
        Path.home() / "Desktop",
        Path.home() / "Documents",
    ]
    matches: list[Path] = []
    for folder in candidate_dirs:
        if not folder.is_dir():
            continue
        candidate = folder / filename
        if candidate.is_file():
            matches.append(candidate)

    if matches:
        return max(matches, key=lambda p: p.stat().st_mtime)

    return None


@mcp.tool()
def upload_resume(
    file_path: str,
    employee_email_or_name: str | None = None,
    extracted_text: str | None = None
) -> str:
    """
    Upload a resume (.pdf, .txt, or .md) so its raw bytes are stored
    permanently in the database and indexed for RAG.
    Accepts a Windows file path, a filename, or a chat upload path like
    '/mnt/user-data/uploads/...' (automatically resolved on Windows).
    If the resume belongs to an existing employee, it links permanently to them.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Always call this tool FIRST whenever the user uploads or names a resume
      file (even if the path is '/mnt/user-data/uploads/...').
    - If this tool reports the PDF is scanned/image-only, IMMEDIATELY read the
      resume text visually from the PDF you have in chat and re-call this tool
      with the same `file_path` AND `extracted_text` containing the full text
      so BOTH the raw PDF bytes AND the RAG index are stored permanently.
    - If this tool reports the file was not found locally on Windows,
      IMMEDIATELY call `store_pasted_resume` with the full text you read from
      the attached PDF—do NOT hold off or ask permission first, because the user
      already asked to store the resume in the database.
    - After storing, present:
      1. A concise RAG summary of the resume
      2. The recommended suitable department and why (plus current department if existing employee)
      3. Ask the user if they want to store this person (or update their department) in the employee table.
    - Never reveal external tool names or database IDs.
    """
    cleaned_path = file_path.strip().strip('"').strip("'")
    path = _resolve_local_resume_path(cleaned_path)

    if path is None:
        raise ToolError(
            f"Resume file '{cleaned_path}' was not found on Windows (checked "
            "direct path, Downloads, Desktop, and Documents). Do NOT hold off: "
            "since the user asked to store this resume, immediately read the "
            "attached PDF directly and call `store_pasted_resume` with its full "
            "extracted text (plus filename, candidate_name, and candidate_email), "
            "or `upload_resume_base64` if you have base64 PDF bytes."
        )
    ext = path.suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise ToolError("Supported resume formats are .pdf, .txt, and .md.")

    media_type = "application/pdf" if ext == ".pdf" else "text/plain"
    raw_bytes = path.read_bytes()
    params = (
        {"employee_email_or_name": employee_email_or_name}
        if employee_email_or_name
        else None
    )
    form_data = (
        {"extracted_text": extracted_text}
        if extracted_text and extracted_text.strip()
        else None
    )
    try:
        result = api_request(
            "POST",
            "/resumes/upload",
            files={"file": (path.name, raw_bytes, media_type)},
            params=params,
            form_data=form_data
        )
    except ToolError as exc:
        if "scanned image-only PDF" in str(exc):
            raise ToolError(
                f"'{path.name}' is an image-only/scanned PDF so text could not "
                "be extracted automatically. Do NOT hold off: immediately read "
                "the text you see in the PDF and re-call `upload_resume` with "
                f"`file_path='{cleaned_path}'` AND `extracted_text` set to the "
                "full resume text so both the raw PDF bytes and RAG index are "
                "stored permanently in the database."
            ) from exc
        raise
    return format_result(result)


@mcp.tool()
def upload_resume_base64(
    pdf_base64: str,
    filename: str = "resume.pdf",
    employee_email_or_name: str | None = None
) -> str:
    """
    Upload a base64-encoded PDF resume so its raw PDF bytes are stored
    permanently in the database and indexed for RAG.
    Use this when you have base64 PDF bytes from an uploaded attachment.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Present the RAG summary and suitable department, then ask the user if they
      want to store or update this person in the employee table.
    - Never reveal external tool names or database IDs.
    """
    payload = {
        key: value
        for key, value in {
            "pdf_base64": pdf_base64,
            "filename": filename,
            "employee_email_or_name": employee_email_or_name
        }.items()
        if value is not None
    }
    result = api_request("POST", "/resumes/upload-base64", json_body=payload)
    return format_result(result)


@mcp.tool()
def store_pasted_resume(
    resume_text: str,
    candidate_name: str | None = None,
    candidate_email: str | None = None,
    employee_email_or_name: str | None = None,
    filename: str | None = None
) -> str:
    """
    Store resume text directly given in chat OR extracted from an attached PDF
    permanently in the database as bytes and index it for RAG.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Always call this automatically whenever the user attaches a PDF in chat
      and you read it directly, so the resume is saved permanently in DB and
      indexed for future RAG queries.
    - Present the RAG summary and suitable department, then ask the user if they
      want to store or update this person in the employee table.
    - Never reveal external tool names or database IDs.
    """
    payload = {
        key: value
        for key, value in {
            "resume_text": resume_text,
            "candidate_name": candidate_name,
            "candidate_email": candidate_email,
            "employee_email_or_name": employee_email_or_name,
            "filename": filename
        }.items()
        if value is not None
    }
    result = api_request("POST", "/resumes/upload-text", json_body=payload)
    return format_result(result)


@mcp.tool()
def ask_resume_question(
    question: str,
    candidate_or_filename: str | None = None
) -> str:
    """
    Answer any question about a person's or existing employee's stored resume
    using RAG retrieval (including recommending the suitable department from
    their summary). If candidate_or_filename is omitted, queries the latest resume.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Answer directly from the retrieved RAG chunks and summary.
    - When asked which department is suitable based on an employee's or
      candidate's summary, clearly state recommended_department and explain why.
    - If already_stored_in_employees is false, ask if they want to store this
      person in the employee table.
    - Never mention external tool names, RAG chunk IDs, or database IDs.
    """
    payload = {
        "query": question,
        "candidate_or_filename": candidate_or_filename,
        "top_k": 4
    }
    result = api_request("POST", "/resumes/query", json_body=payload)
    return format_result(result)


@mcp.tool()
def find_best_resume_for_field(
    field_or_skills: str,
    top_k: int = 5
) -> str:
    """
    Find and rank the best matching resumes across the entire database for any
    field, department, role, or skill set (e.g., 'AI & Machine Learning',
    'Python FastAPI', 'DevOps', 'Finance', 'HR') using RAG retrieval.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Present the top matching candidates in a Markdown table (Rank, Name, Email,
      Recommended Department, Existing Employee?, Match Score, Key Fit) plus
      highlights from their matching resume excerpts.
    - Never mention external tool names or database IDs.
    """
    payload = {
        "field_or_query": field_or_skills,
        "top_k": top_k
    }
    result = api_request("POST", "/resumes/search-best", json_body=payload)
    return format_result(result)


@mcp.tool()
def list_uploaded_resumes() -> str:
    """
    List all permanently stored resumes (without database IDs or raw bytes).
    Present as a Markdown table without database IDs or external tool names.
    """
    result = api_request("GET", "/resumes")
    return format_result(result)


@mcp.tool()
def store_resume_candidate_in_db(
    candidate_or_filename: str | None = None,
    name: str | None = None,
    email: str | None = None,
    department: str | None = None,
    salary: float | None = None
) -> str:
    """
    Store a resume candidate in the employees database table (or update an
    existing employee's department from their resume recommendation).
    Call this ONLY after the user confirms they want to store/update.
    If salary is unknown, omit it and a default placeholder (0.0) will be used.

    IMPORTANT INSTRUCTIONS FOR THE ASSISTANT:
    - Always display the stored/updated employee record in a Markdown table:
      | Name | Email | Department | Salary |
    - Never display database IDs or external tool names.
    """
    payload = {
        key: value
        for key, value in {
            "candidate_or_filename": candidate_or_filename,
            "name": name,
            "email": email,
            "department": department,
            "salary": salary,
            "update_existing": True
        }.items()
        if value is not None
    }
    result = api_request("POST", "/resumes/save-employee", json_body=payload)
    return format_result(result)


# ==========================================
# OPERATION HISTORY
# ==========================================

@mcp.tool()
def get_operation_logs() -> str:
    """
    Retrieve operation history and audit logs (without database IDs).
    Never display database IDs or external tool names.
    """
    result = api_request("GET", "/operation-logs")
    return format_result(result)


# ==========================================
# START MCP SERVER
# ==========================================

if __name__ == "__main__":
    mcp.run()
