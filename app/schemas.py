
from pydantic import BaseModel, EmailStr, Field


class EmployeeCreate(BaseModel):

    name: str = Field(min_length=2, max_length=100)

    email: EmailStr

    department: str

    salary: float = Field(ge=0)


class EmployeeResponse(BaseModel):

    id: int

    name: str

    email: str

    department: str

    salary: float

    class Config:
        from_attributes = True


class EmployeeUpdate(BaseModel):

    name: str | None = None

    email: EmailStr | None = None

    department: str | None = None

    salary: float | None = Field(default=None, ge=0)


# ==========================================
# EMPLOYEE DELETION REQUEST SCHEMAS
# ==========================================

class DeletionRequestCreate(BaseModel):
    employee_id: int = Field(gt=0)
    reason: str = Field(min_length=5, max_length=500)


class DeletionRequestConfirm(BaseModel):
    confirmed: bool


# ==========================================
# RESUME & RAG SCHEMAS
# ==========================================

class ResumeQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    candidate_or_filename: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)


class ResumeSaveEmployeeRequest(BaseModel):
    candidate_or_filename: str | None = None
    name: str | None = Field(default=None, min_length=2, max_length=100)
    email: EmailStr | None = None
    department: str | None = None
    salary: float | None = Field(default=None, ge=0)
    update_existing: bool = True


class ResumeTextUploadRequest(BaseModel):
    resume_text: str = Field(min_length=20)
    candidate_name: str | None = None
    candidate_email: EmailStr | None = None
    employee_email_or_name: str | None = None
    filename: str | None = None


class ResumeSearchBestRequest(BaseModel):
    field_or_query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class ResumeBase64UploadRequest(BaseModel):
    pdf_base64: str = Field(min_length=10)
    filename: str = Field(default="resume.pdf", min_length=1)
    employee_email_or_name: str | None = None



