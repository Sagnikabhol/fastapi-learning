
import base64
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

from fastapi import (
    FastAPI,
    Depends,
    Form,
    HTTPException,
    Query,
    status,
    UploadFile,
    File
)
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from .database import engine, Base, get_db, ensure_resume_schema
from .models import (
    Employee,
    UploadedFile,
    OperationLog,
    DeletionRequest,
    Resume,
    ResumeChunk
)
from .schemas import (
    EmployeeCreate,
    EmployeeResponse,
    EmployeeUpdate,
    DeletionRequestCreate,
    DeletionRequestConfirm,
    ResumeQueryRequest,
    ResumeSaveEmployeeRequest,
    ResumeTextUploadRequest,
    ResumeSearchBestRequest,
    ResumeBase64UploadRequest
)
from .rag_utils import (
    extract_resume_text,
    chunk_text,
    compute_term_freqs,
    score_chunks,
    rank_resumes_for_field,
    extract_candidate_info,
    recommend_department,
    build_resume_summary
)
from .user_models import User
from .user_schemas import UserRegister, UserResponse, TokenResponse

from .auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
    require_admin
)

from .logging_utils import log_operation


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================
# DATABASE TABLE CREATION
# ==========================================

Base.metadata.create_all(bind=engine)
ensure_resume_schema()


# ==========================================
# CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Employee Management API",
    description="CRUD operations using FastAPI and SQLite with JWT Authentication",
    version="1.0.0"
)


# ==========================================
# FILE UPLOAD CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".xlsx"
}

MAX_FILE_SIZE = 5 * 1024 * 1024


# ==========================================
# USER REGISTRATION
# ==========================================

@app.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register_user(
    user_data: UserRegister,
    db: Session = Depends(get_db)
):
    existing_user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )

    hashed_password = hash_password(user_data.password)

    new_user = User(
        email=user_data.email,
        hashed_password=hashed_password,
        role="employee"
    )

    try:
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        return new_user

    except Exception:
        db.rollback()
        logger.exception("User registration failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User registration failed"
        )


# ==========================================
# USER LOGIN
# ==========================================

@app.post("/login", response_model=TokenResponse)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == form_data.username
    ).first()

    if not user or not verify_password(
        form_data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"}
        )

    access_token = create_access_token(
        data={"sub": str(user.id)}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }


# ==========================================
# ADMIN-ONLY ENDPOINT
# ==========================================

@app.get("/admin/dashboard")
def admin_dashboard(
    current_admin: User = Depends(require_admin)
):
    return {
        "message": "Welcome to the admin dashboard",
        "admin_email": current_admin.email,
        "role": current_admin.role
    }


# ==========================================
# CREATE EMPLOYEE WITH AUDIT LOG
# ==========================================

@app.post(
    "/employees",
    response_model=EmployeeResponse,
    status_code=status.HTTP_201_CREATED
)
def create_employee(
    employee: EmployeeCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    existing_employee = db.query(Employee).filter(
        Employee.email == employee.email
    ).first()

    if existing_employee:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already exists"
        )

    new_employee = Employee(**employee.model_dump())

    try:
        db.add(new_employee)
        db.flush()

        log_operation(
            db=db,
            action="CREATE",
            entity_type="Employee",
            entity_id=new_employee.id,
            reason="New employee creation",
            current_user=current_user,
            operation_status="SUCCESS",
            details=f"Created employee: {new_employee.name}"
        )

        db.commit()
        db.refresh(new_employee)

        return new_employee

    except Exception:
        db.rollback()
        logger.exception("Employee creation failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Employee creation failed"
        )


# ==========================================
# READ ALL EMPLOYEES
# ==========================================

@app.get(
    "/employees",
    response_model=list[EmployeeResponse]
)
def get_employees(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return db.query(Employee).all()


# ==========================================
# READ ONE EMPLOYEE
# ==========================================

@app.get(
    "/employees/{employee_id}",
    response_model=EmployeeResponse
)
def get_employee(
    employee_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    employee = db.query(Employee).filter(
        Employee.id == employee_id
    ).first()

    if not employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee not found"
        )

    return employee


# ==========================================
# REQUEST EMPLOYEE DELETION
# ==========================================

@app.post(
    "/employees/deletion-request",
    status_code=status.HTTP_201_CREATED
)
def request_employee_deletion(
    request_data: DeletionRequestCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    employee = db.query(Employee).filter(
        Employee.id == request_data.employee_id
    ).first()

    if not employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee not found"
        )

    existing_request = db.query(DeletionRequest).filter(
        DeletionRequest.employee_id == employee.id,
        DeletionRequest.status == "PENDING"
    ).first()

    if existing_request:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A pending deletion request already exists for this employee"
        )

    try:
        current_time = datetime.now(timezone.utc).isoformat()

        deletion_request = DeletionRequest(
            employee_id=employee.id,
            employee_name=employee.name,
            employee_email=employee.email,
            reason=request_data.reason,
            requested_by=current_user.email,
            status="PENDING",
            requested_at=current_time
        )

        db.add(deletion_request)
        db.flush()

        log_operation(
            db=db,
            action="DELETE_REQUEST",
            entity_type="Employee",
            entity_id=employee.id,
            reason=request_data.reason,
            current_user=current_user,
            operation_status="PENDING",
            details=(
                f"Deletion requested for employee: "
                f"{employee.name}. Request ID: {deletion_request.id}"
            )
        )

        db.commit()
        db.refresh(deletion_request)

        return {
            "message": "Deletion request created successfully",
            "request_id": deletion_request.id,
            "employee_id": employee.id,
            "employee_name": employee.name,
            "employee_email": employee.email,
            "reason": deletion_request.reason,
            "requested_by": deletion_request.requested_by,
            "status": deletion_request.status,
            "confirmation_required": True,
            "note": "Employee has NOT been deleted. Explicit confirmation is required."
        }

    except Exception:
        db.rollback()
        logger.exception("Employee deletion request failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create employee deletion request"
        )


# ==========================================
# CONFIRM EMPLOYEE DELETION
# ==========================================

@app.post("/deletion-requests/{request_id}/confirm")
def confirm_employee_deletion(
    request_id: int,
    request_data: DeletionRequestConfirm,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    deletion_request = db.query(DeletionRequest).filter(
        DeletionRequest.id == request_id
    ).first()

    if not deletion_request:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Deletion request not found"
        )

    if deletion_request.status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This deletion request is no longer pending"
        )

    if not request_data.confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit confirmation is required"
        )

    if (
        current_user.email != deletion_request.requested_by
        and current_user.role != "admin"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to confirm this request"
        )

    employee = db.query(Employee).filter(
        Employee.id == deletion_request.employee_id
    ).first()

    if not employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee no longer exists"
        )

    try:
        employee_details = (
            f"Deleted employee: {employee.name}, "
            f"Email: {employee.email}, "
            f"Department: {employee.department}"
        )

        current_time = datetime.now(timezone.utc).isoformat()

        deletion_request.status = "COMPLETED"
        deletion_request.confirmed_by = current_user.email
        deletion_request.confirmed_at = current_time

        db.delete(employee)
        db.flush()

        log_operation(
            db=db,
            action="DELETE",
            entity_type="Employee",
            entity_id=deletion_request.employee_id,
            reason=deletion_request.reason,
            current_user=current_user,
            operation_status="SUCCESS",
            details=employee_details
        )

        db.commit()

        return {
            "message": "Employee deleted successfully",
            "request_id": request_id,
            "employee_id": deletion_request.employee_id,
            "employee_name": deletion_request.employee_name,
            "employee_email": deletion_request.employee_email,
            "status": deletion_request.status,
            "confirmed_by": current_user.email
        }

    except Exception:
        db.rollback()
        logger.exception("Employee deletion confirmation failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to confirm employee deletion"
        )


@app.get("/deletion-requests/pending")
def get_pending_deletion_requests(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    pending = (
        db.query(DeletionRequest)
        .filter(DeletionRequest.status == "PENDING")
        .order_by(DeletionRequest.id.desc())
        .all()
    )
    return {
        "pending_requests": [
            {
                "request_id": req.id,
                "employee_id": req.employee_id,
                "employee_name": req.employee_name,
                "employee_email": req.employee_email,
                "reason": req.reason,
                "requested_by": req.requested_by,
                "status": req.status,
                "requested_at": req.requested_at
            }
            for req in pending
        ]
    }


# ==========================================
# GET OPERATION HISTORY
# ==========================================

@app.get("/operation-logs")
def get_operation_logs(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    logs = (
        db.query(OperationLog)
        .order_by(OperationLog.id.desc())
        .all()
    )

    return {
        "total": len(logs),
        "operation_logs": [
            {
                "id": log.id,
                "action": log.action,
                "entity_type": log.entity_type,
                "entity_id": log.entity_id,
                "reason": log.reason,
                "performed_by": log.performed_by,
                "status": log.status,
                "details": log.details,
                "created_at": log.created_at
            }
            for log in logs
        ]
    }


# ==========================================
# UPDATE EMPLOYEE WITH AUDIT LOG
# ==========================================

@app.put(
    "/employees/{employee_id}",
    response_model=EmployeeResponse
)
def update_employee(
    employee_id: int,
    employee_data: EmployeeUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    employee = db.query(Employee).filter(
        Employee.id == employee_id
    ).first()

    if not employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee not found"
        )

    update_data = employee_data.model_dump(exclude_unset=True)

    if not update_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No update data provided"
        )

    update_data = {
        key: value
        for key, value in update_data.items()
        if getattr(employee, key) != value
    }

    if not update_data:
        return employee

    if "email" in update_data:
        existing_email = db.query(Employee).filter(
            Employee.email == update_data["email"],
            Employee.id != employee_id
        ).first()

        if existing_email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already exists"
            )

    try:
        old_values = {
            key: getattr(employee, key)
            for key in update_data
        }

        for key, value in update_data.items():
            setattr(employee, key, value)

        db.flush()

        changes = ", ".join(
            f"{key}: {old_values[key]} -> {value}"
            for key, value in update_data.items()
        )

        log_operation(
            db=db,
            action="UPDATE",
            entity_type="Employee",
            entity_id=employee.id,
            reason="Employee information update",
            current_user=current_user,
            operation_status="SUCCESS",
            details=changes
        )

        db.commit()
        db.refresh(employee)

        return employee

    except Exception:
        db.rollback()
        logger.exception("Employee update failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Employee update failed"
        )


# ==========================================
# UPLOAD FILE
# ==========================================

@app.post(
    "/files/upload",
    status_code=status.HTTP_201_CREATED
)
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type"
        )

    original_filename = Path(file.filename or "unknown").name

    stored_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / stored_filename

    file_saved = False

    try:
        contents = await file.read(MAX_FILE_SIZE + 1)

        if not contents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file is not allowed"
            )

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File size exceeds 5 MB"
            )

        with open(file_path, "wb") as uploaded_file:
            uploaded_file.write(contents)

        file_saved = True

        uploaded = UploadedFile(
            original_filename=original_filename,
            stored_filename=stored_filename,
            file_path=str(file_path),
            file_size=len(contents),
            content_type=file.content_type
        )

        db.add(uploaded)
        db.commit()
        db.refresh(uploaded)

        return {
            "message": "File uploaded successfully",
            "file_id": uploaded.id,
            "original_filename": uploaded.original_filename,
            "stored_filename": uploaded.stored_filename,
            "file_size": uploaded.file_size,
            "content_type": uploaded.content_type,
            "storage_location": str(file_path),
            "database": "File metadata saved successfully"
        }

    except HTTPException:
        raise

    except Exception:
        db.rollback()
        logger.exception("File upload failed")

        if file_saved and file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File upload failed. Check the server terminal for details."
        )

    finally:
        await file.close()


# ==========================================
# DOWNLOAD FILE
# ==========================================

@app.get("/files/{file_id}/download")
def download_file(
    file_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    uploaded = db.query(UploadedFile).filter(
        UploadedFile.id == file_id
    ).first()

    if not uploaded:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File record not found"
        )

    file_path = UPLOAD_DIR / uploaded.stored_filename

    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Actual file not found on server"
        )

    return FileResponse(
        path=file_path,
        filename=uploaded.original_filename,
        media_type=uploaded.content_type or "application/octet-stream"
    )


# ==========================================
# DELETE UPLOADED FILE
# ==========================================

@app.delete("/files/{file_id}")
def delete_uploaded_file(
    file_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    uploaded = db.query(UploadedFile).filter(
        UploadedFile.id == file_id
    ).first()

    if not uploaded:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File record not found"
        )

    file_path = UPLOAD_DIR / uploaded.stored_filename

    try:
        db.delete(uploaded)
        db.commit()

        if file_path.is_file():
            file_path.unlink()

        return {
            "message": "File and database record deleted successfully",
            "file_id": file_id
        }

    except Exception:
        db.rollback()
        logger.exception("File deletion failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File deletion failed"
        )


# ==========================================
# RESUME PDF STORAGE (BYTES) & RAG
# ==========================================

MAX_RESUME_SIZE = 10 * 1024 * 1024


def _match_existing_employee(
    db: Session,
    employee_email_or_name: str | None = None,
    candidate_email: str | None = None,
    candidate_name: str | None = None
) -> Employee | None:
    """Match an existing Employee by explicit identifier, candidate email, or unique name."""
    if employee_email_or_name and employee_email_or_name.strip():
        needle = employee_email_or_name.strip().lower()
        employees = db.query(Employee).all()
        for emp in employees:
            if emp.email.lower() == needle:
                return emp
        name_matches = [emp for emp in employees if emp.name.lower() == needle]
        if len(name_matches) == 1:
            return name_matches[0]

    if candidate_email:
        emp = db.query(Employee).filter(
            Employee.email.ilike(candidate_email.strip())
        ).first()
        if emp:
            return emp

    if candidate_name:
        matches = db.query(Employee).filter(
            Employee.name.ilike(candidate_name.strip())
        ).all()
        if len(matches) == 1:
            return matches[0]

    return None


def _find_resume(db: Session, candidate_or_filename: str | None) -> Resume:
    """Resolve a resume by filename, candidate name/email, or linked employee."""
    query = db.query(Resume).order_by(Resume.id.desc())
    if not candidate_or_filename or not candidate_or_filename.strip():
        resume = query.first()
        if not resume:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No uploaded resumes found."
            )
        return resume

    needle = candidate_or_filename.strip().lower()

    # Check if identifier corresponds to an existing employee with a linked resume
    linked_emp = _match_existing_employee(db, employee_email_or_name=candidate_or_filename)
    if linked_emp:
        emp_resume = (
            db.query(Resume)
            .filter(Resume.employee_id == linked_emp.id)
            .order_by(Resume.id.desc())
            .first()
        )
        if emp_resume:
            return emp_resume

    resumes = query.all()
    for resume in resumes:
        if (
            resume.filename.lower() == needle
            or (resume.candidate_name and resume.candidate_name.lower() == needle)
            or (resume.candidate_email and resume.candidate_email.lower() == needle)
        ):
            return resume

    for resume in resumes:
        if (
            needle in resume.filename.lower()
            or (resume.candidate_name and needle in resume.candidate_name.lower())
            or (resume.candidate_email and needle in resume.candidate_email.lower())
        ):
            return resume

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No resume matching '{candidate_or_filename}' was found."
    )


def _save_resume_record(
    db: Session,
    current_user: User,
    raw_bytes: bytes,
    filename: str,
    content_type: str,
    extracted_text: str,
    candidate_name: str | None = None,
    candidate_email: str | None = None,
    employee_email_or_name: str | None = None
) -> dict:
    """Persist resume bytes, RAG chunks, summary, and optional employee link."""
    parsed_name, parsed_email = extract_candidate_info(extracted_text, filename)
    final_name = candidate_name or parsed_name
    final_email = candidate_email or parsed_email

    existing_emp = _match_existing_employee(
        db,
        employee_email_or_name=employee_email_or_name,
        candidate_email=final_email,
        candidate_name=final_name
    )
    if existing_emp:
        final_name = final_name or existing_emp.name
        final_email = final_email or existing_emp.email

    recommended_dept, dept_reason = recommend_department(extracted_text)
    summary = build_resume_summary(
        extracted_text,
        final_name,
        final_email,
        recommended_dept,
        dept_reason
    )
    chunks = chunk_text(extracted_text)
    now_iso = datetime.now(timezone.utc).isoformat()

    resume = Resume(
        employee_id=existing_emp.id if existing_emp else None,
        filename=filename,
        content_type=content_type,
        file_size=len(raw_bytes),
        file_bytes=raw_bytes,
        candidate_name=final_name,
        candidate_email=final_email,
        extracted_text=extracted_text,
        summary=summary,
        recommended_department=recommended_dept,
        uploaded_by=current_user.email,
        created_at=now_iso
    )
    db.add(resume)
    db.flush()

    for idx, chunk_str in enumerate(chunks):
        db.add(
            ResumeChunk(
                resume_id=resume.id,
                chunk_index=idx,
                chunk_text=chunk_str,
                term_freqs_json=json.dumps(compute_term_freqs(chunk_str))
            )
        )

    log_operation(
        db=db,
        action="UPLOAD_RESUME",
        entity_type="Resume",
        entity_id=resume.id,
        reason="Resume stored as bytes in database and indexed for RAG",
        current_user=current_user,
        operation_status="SUCCESS",
        details=(
            f"Stored {filename} ({len(raw_bytes)} bytes) in DB; "
            f"recommended department: {recommended_dept}"
            + (f"; linked to existing employee {existing_emp.email}" if existing_emp else "")
        )
    )

    db.commit()
    db.refresh(resume)

    return {
        "message": "Resume stored permanently in database as bytes and indexed for RAG.",
        "filename": resume.filename,
        "file_size": resume.file_size,
        "stored_as_bytes": True,
        "chunks_indexed": len(chunks),
        "candidate_name": resume.candidate_name,
        "candidate_email": resume.candidate_email,
        "linked_existing_employee": existing_emp is not None,
        "current_employee_department": existing_emp.department if existing_emp else None,
        "recommended_department": resume.recommended_department,
        "department_reason": dept_reason,
        "summary": resume.summary,
        "ask_user_to_store": (
            "Ask the user if they want to update this employee's department in the employees table."
            if existing_emp
            else "Ask the user if they want to store this candidate in the employees database table."
        )
    }


@app.post(
    "/resumes/upload",
    status_code=status.HTTP_201_CREATED
)
async def upload_resume_pdf(
    file: UploadFile = File(...),
    extracted_text: str | None = Form(default=None),
    employee_email_or_name: str | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    original_filename = Path(file.filename or "resume.pdf").name
    extension = Path(original_filename).suffix.lower()

    if extension not in {".pdf", ".txt", ".md"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Supported resume formats are .pdf, .txt, and .md."
        )

    try:
        contents = await file.read(MAX_RESUME_SIZE + 1)

        if not contents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty resume file is not allowed."
            )

        if len(contents) > MAX_RESUME_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Resume file exceeds 10 MB limit."
            )

        try:
            final_text = extract_resume_text(contents, original_filename)
        except ValueError as exc:
            if extracted_text and extracted_text.strip():
                final_text = extracted_text.strip()
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc)
                ) from exc

        return _save_resume_record(
            db=db,
            current_user=current_user,
            raw_bytes=contents,
            filename=original_filename,
            content_type=file.content_type or "application/pdf",
            extracted_text=final_text,
            employee_email_or_name=employee_email_or_name
        )

    except HTTPException:
        raise

    except Exception:
        db.rollback()
        logger.exception("Resume upload failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Resume upload failed"
        )

    finally:
        await file.close()


@app.post(
    "/resumes/upload-text",
    status_code=status.HTTP_201_CREATED
)
def upload_resume_text(
    payload: ResumeTextUploadRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    raw_bytes = payload.resume_text.encode("utf-8")
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", payload.candidate_name or "candidate").strip("_") or "candidate"
    filename = Path(payload.filename).name if payload.filename else f"{safe_stem}_resume.txt"

    try:
        return _save_resume_record(
            db=db,
            current_user=current_user,
            raw_bytes=raw_bytes,
            filename=filename,
            content_type="text/plain",
            extracted_text=payload.resume_text.strip(),
            candidate_name=payload.candidate_name,
            candidate_email=str(payload.candidate_email) if payload.candidate_email else None,
            employee_email_or_name=payload.employee_email_or_name
        )
    except Exception:
        db.rollback()
        logger.exception("Resume text upload failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store resume text"
        )


@app.post(
    "/resumes/upload-base64",
    status_code=status.HTTP_201_CREATED
)
def upload_resume_base64(
    payload: ResumeBase64UploadRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    original_filename = Path(payload.filename or "resume.pdf").name
    if not original_filename.lower().endswith(".pdf"):
        original_filename = f"{original_filename}.pdf"

    try:
        raw_bytes = base64.b64decode(payload.pdf_base64, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 PDF content."
        ) from exc

    if not raw_bytes or len(raw_bytes) > MAX_RESUME_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF must be non-empty and under 10 MB."
        )

    try:
        extracted_text = extract_resume_text(raw_bytes, original_filename)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc)
        ) from exc

    try:
        return _save_resume_record(
            db=db,
            current_user=current_user,
            raw_bytes=raw_bytes,
            filename=original_filename,
            content_type="application/pdf",
            extracted_text=extracted_text,
            employee_email_or_name=payload.employee_email_or_name
        )
    except Exception:
        db.rollback()
        logger.exception("Base64 resume upload failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store base64 PDF resume"
        )


@app.get("/resumes")
def list_resumes(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    resumes = db.query(Resume).order_by(Resume.id.desc()).all()
    employees_by_id = {e.id: e for e in db.query(Employee).all()}
    employees_by_email = {e.email.lower(): e for e in employees_by_id.values()}

    items = []
    for r in resumes:
        linked_emp = employees_by_id.get(r.employee_id) if r.employee_id else None
        if not linked_emp and r.candidate_email:
            linked_emp = employees_by_email.get(r.candidate_email.lower())
        items.append({
            "id": r.id,
            "filename": r.filename,
            "file_size": r.file_size,
            "candidate_name": r.candidate_name,
            "candidate_email": r.candidate_email,
            "is_existing_employee": linked_emp is not None,
            "current_employee_department": linked_emp.department if linked_emp else None,
            "recommended_department": r.recommended_department,
            "summary": r.summary,
            "created_at": r.created_at
        })

    return {
        "total": len(items),
        "resumes": items
    }


@app.get("/resumes/{resume_id}/download")
def download_resume_pdf(
    resume_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume not found"
        )
    return Response(
        content=resume.file_bytes,
        media_type=resume.content_type or "application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{resume.filename}"'
        }
    )


@app.post("/resumes/query")
def query_resume_rag(
    payload: ResumeQueryRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    resume = _find_resume(db, payload.candidate_or_filename)
    chunks = (
        db.query(ResumeChunk)
        .filter(ResumeChunk.resume_id == resume.id)
        .order_by(ResumeChunk.chunk_index.asc())
        .all()
    )

    ranked = score_chunks(payload.query, chunks, top_k=payload.top_k)

    linked_emp = None
    if resume.employee_id:
        linked_emp = db.query(Employee).filter(Employee.id == resume.employee_id).first()
    if not linked_emp and resume.candidate_email:
        linked_emp = db.query(Employee).filter(
            Employee.email.ilike(resume.candidate_email)
        ).first()

    return {
        "filename": resume.filename,
        "candidate_name": resume.candidate_name,
        "candidate_email": resume.candidate_email,
        "is_existing_employee": linked_emp is not None,
        "current_employee_department": linked_emp.department if linked_emp else None,
        "recommended_department": resume.recommended_department,
        "summary": resume.summary,
        "already_stored_in_employees": linked_emp is not None,
        "retrieved_chunks": [
            {
                "chunk_index": chunk.chunk_index,
                "relevance_score": score,
                "text": chunk.chunk_text
            }
            for chunk, score in ranked
        ]
    }


@app.post("/resumes/search-best")
def search_best_resumes(
    payload: ResumeSearchBestRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    resumes = db.query(Resume).order_by(Resume.id.desc()).all()
    if not resumes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No resumes have been uploaded yet."
        )

    chunks_by_resume: dict[int, list] = {}
    for chunk in db.query(ResumeChunk).order_by(ResumeChunk.chunk_index.asc()).all():
        chunks_by_resume.setdefault(chunk.resume_id, []).append(chunk)

    ranked = rank_resumes_for_field(
        payload.field_or_query,
        resumes,
        chunks_by_resume,
        top_k=payload.top_k
    )

    employees_by_id = {e.id: e for e in db.query(Employee).all()}
    employees_by_email = {e.email.lower(): e for e in employees_by_id.values()}

    matches = []
    for idx, entry in enumerate(ranked, start=1):
        r = entry["resume"]
        linked_emp = employees_by_id.get(r.employee_id) if r.employee_id else None
        if not linked_emp and r.candidate_email:
            linked_emp = employees_by_email.get(r.candidate_email.lower())
        matches.append({
            "rank": idx,
            "filename": r.filename,
            "candidate_name": r.candidate_name,
            "candidate_email": r.candidate_email,
            "recommended_department": r.recommended_department,
            "match_score": entry["match_score"],
            "is_existing_employee": linked_emp is not None,
            "current_employee_department": linked_emp.department if linked_emp else None,
            "summary": r.summary,
            "matching_excerpts": entry["matching_excerpts"]
        })

    return {
        "field_or_query": payload.field_or_query,
        "total_resumes_searched": len(resumes),
        "matches_found": len(matches),
        "best_candidates": matches
    }


@app.post(
    "/resumes/save-employee",
    status_code=status.HTTP_201_CREATED
)
def save_resume_as_employee(
    payload: ResumeSaveEmployeeRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    resume = _find_resume(db, payload.candidate_or_filename)

    name = (
        payload.name
        or resume.candidate_name
        or Path(resume.filename).stem
    ).strip()
    if len(name) < 2:
        name = "Candidate"

    email = str(payload.email) if payload.email else resume.candidate_email
    if not email:
        slug = re.sub(r"[^a-z0-9]+", ".", name.lower()).strip(".") or "candidate"
        email = f"{slug}.{uuid4().hex[:6]}@pending.local"

    department = (payload.department or resume.recommended_department).strip()

    existing = None
    if resume.employee_id:
        existing = db.query(Employee).filter(Employee.id == resume.employee_id).first()
    if not existing:
        existing = db.query(Employee).filter(Employee.email.ilike(email)).first()

    if existing:
        if not payload.update_existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"An employee with email '{existing.email}' already exists."
            )

        old_dept = existing.department
        existing.department = department
        if payload.name:
            existing.name = name
        if payload.salary is not None:
            existing.salary = float(payload.salary)
        resume.employee_id = existing.id

        try:
            db.flush()
            log_operation(
                db=db,
                action="UPDATE",
                entity_type="Employee",
                entity_id=existing.id,
                reason=f"Updated department from uploaded resume ({resume.filename})",
                current_user=current_user,
                operation_status="SUCCESS",
                details=f"department: {old_dept} -> {existing.department}"
            )
            db.commit()
            db.refresh(existing)

            return {
                "message": "Existing employee updated in database using resume recommendation.",
                "employee": {
                    "name": existing.name,
                    "email": existing.email,
                    "department": existing.department,
                    "salary": existing.salary
                }
            }
        except Exception:
            db.rollback()
            logger.exception("Updating existing employee from resume failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to update existing employee from resume"
            )

    salary = float(payload.salary) if payload.salary is not None else 0.0

    new_employee = Employee(
        name=name,
        email=email,
        department=department,
        salary=salary
    )

    try:
        db.add(new_employee)
        db.flush()
        resume.employee_id = new_employee.id

        log_operation(
            db=db,
            action="CREATE",
            entity_type="Employee",
            entity_id=new_employee.id,
            reason=f"Stored candidate from uploaded resume ({resume.filename})",
            current_user=current_user,
            operation_status="SUCCESS",
            details=(
                f"Created employee: {new_employee.name} "
                f"({new_employee.department})"
            )
        )

        db.commit()
        db.refresh(new_employee)

        return {
            "message": "Candidate stored in employees database successfully.",
            "employee": {
                "name": new_employee.name,
                "email": new_employee.email,
                "department": new_employee.department,
                "salary": new_employee.salary
            }
        }

    except Exception:
        db.rollback()
        logger.exception("Saving resume candidate failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save candidate to employees table"
        )
