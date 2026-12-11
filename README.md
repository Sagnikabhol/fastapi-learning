# Employee & Resume Management System (FastAPI + SQLite + MCP RAG)

A FastAPI backend and MCP server connecting SQLite-backed employee management, two-stage audit-logged deletion, and local BM25 RAG resume analysis to Claude Desktop.

## Features

- **Authentication & RBAC:** User registration (`/register`), Argon2 password hashing (`pwdlib`), JWT Bearer authentication (`/login`), and admin-only route protection (`/admin/dashboard`).
- **Employee CRUD & Audit Trail:** Create, read, and update employees with automatic operation logging in `operation_logs`.
- **Two-Stage Employee Deletion:** Requires creating a deletion request with a reason (`POST /employees/deletion-request`) followed by explicit confirmation (`POST /deletion-requests/{request_id}/confirm`).
- **Permanent Resume Storage (Bytes) & Local RAG:**
  - Uploads `.pdf`, `.txt`, and `.md` resumes (`POST /resumes/upload`), base64 PDFs (`POST /resumes/upload-base64`), or pasted resume text (`POST /resumes/upload-text`), storing raw bytes in SQLite `resumes.file_bytes`.
  - Extracts PDF text using `pypdf`, splits into overlapping chunks (`resume_chunks`), and indexes term frequencies for BM25 retrieval.
  - Links resumes to existing employees when matched, recommends suitable departments, ranks the best candidates across all stored resumes for a given field (`POST /resumes/search-best`), and saves/updates candidates in `employees` (`POST /resumes/save-employee`).
- **Claude Desktop MCP Bridge (`mcp_server/server.py`):** Exposes 14 tools over stdio, resolves employees by name/email while hiding internal database IDs, and formats employee records as Markdown tables.

## Project Structure

```text
fastapi-learning/
├── app/
│   ├── __init__.py
│   ├── auth.py              # Password hashing & JWT verification
│   ├── database.py          # SQLite engine, sessions & schema migration helper
│   ├── logging_utils.py     # Audit log writer
│   ├── main.py              # FastAPI app & all API routes
│   ├── models.py            # Employee, UploadedFile, OperationLog, DeletionRequest, Resume, ResumeChunk
│   ├── rag_utils.py         # PDF extraction, chunking, BM25 RAG & department scoring
│   ├── schemas.py           # Pydantic request/response schemas
│   ├── user_models.py       # User SQLAlchemy model
│   └── user_schemas.py      # User & Token Pydantic schemas
├── mcp_server/
│   └── server.py            # MCP stdio bridge for Claude Desktop
├── migrate_uploaded_files.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup & Running Locally

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your values:
```powershell
Copy-Item .env.example .env
```

Required variables:
- `JWT_SECRET_KEY` — secret key for signing JWT tokens
- `JWT_ALGORITHM` — defaults to `HS256`
- `ACCESS_TOKEN_EXPIRE_MINUTES` — defaults to `30`
- `FASTAPI_BASE_URL` — defaults to `http://127.0.0.1:8000`
- `MCP_API_EMAIL` / `MCP_API_PASSWORD` — registered user credentials for MCP authentication

### 3. Start the FastAPI Server
Run from the repository root so `employees.db` and `.env` resolve correctly:
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload
```
Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 4. Connect to Claude Desktop
Add the `employee-management` entry to your `claude_desktop_config.json` (UTF-8 without BOM):
```json
{
  "mcpServers": {
    "employee-management": {
      "command": "C:\\path\\to\\fastapi-learning\\.venv\\Scripts\\python.exe",
      "args": [
        "C:\\path\\to\\fastapi-learning\\mcp_server\\server.py"
      ]
    }
  }
}
```
Fully quit Claude Desktop (including the system tray icon) and relaunch it after editing the config.
