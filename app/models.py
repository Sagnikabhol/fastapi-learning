
from sqlalchemy import Column, Integer, String, Float, LargeBinary, Text, ForeignKey
from .database import Base


class Employee(Base):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False)
    department = Column(String, nullable=False)
    salary = Column(Float, nullable=False)


class UploadedFile(Base):
    __tablename__ = "uploaded_files"

    id = Column(Integer, primary_key=True, index=True)
    original_filename = Column(String, nullable=False)
    stored_filename = Column(String, unique=True, nullable=False)
    file_path = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    content_type = Column(String, nullable=True)


class OperationLog(Base):
    __tablename__ = "operation_logs"

    id = Column(Integer, primary_key=True, index=True)
    action = Column(String, nullable=False)
    entity_type = Column(String, nullable=False)
    entity_id = Column(Integer, nullable=True)
    reason = Column(String, nullable=True)
    performed_by = Column(String, nullable=False)
    status = Column(String, nullable=False)
    details = Column(String, nullable=True)
    created_at = Column(
        String,
        nullable=False
    )


# ==========================================
# EMPLOYEE DELETION REQUEST MODEL
# ==========================================

class DeletionRequest(Base):
    __tablename__ = "deletion_requests"

    id = Column(Integer, primary_key=True, index=True)

    employee_id = Column(Integer, nullable=False)
    employee_name = Column(String, nullable=False)
    employee_email = Column(String, nullable=False)

    reason = Column(String, nullable=False)

    requested_by = Column(String, nullable=False)

    status = Column(String, nullable=False, default="PENDING")

    requested_at = Column(String, nullable=False)

    confirmed_by = Column(String, nullable=True)
    confirmed_at = Column(String, nullable=True)


# ==========================================
# RESUME PDF & RAG CHUNK MODELS
# ==========================================

class Resume(Base):
    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(
        Integer,
        ForeignKey("employees.id", ondelete="SET NULL"),
        nullable=True,
        index=True
    )
    filename = Column(String, nullable=False)
    content_type = Column(String, nullable=False, default="application/pdf")
    file_size = Column(Integer, nullable=False)
    file_bytes = Column(LargeBinary, nullable=False)
    candidate_name = Column(String, nullable=True)
    candidate_email = Column(String, nullable=True)
    extracted_text = Column(Text, nullable=False)
    summary = Column(Text, nullable=False)
    recommended_department = Column(String, nullable=False)
    uploaded_by = Column(String, nullable=False)
    created_at = Column(String, nullable=False)


class ResumeChunk(Base):
    __tablename__ = "resume_chunks"

    id = Column(Integer, primary_key=True, index=True)
    resume_id = Column(
        Integer,
        ForeignKey("resumes.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    chunk_index = Column(Integer, nullable=False)
    chunk_text = Column(Text, nullable=False)
    term_freqs_json = Column(Text, nullable=False)


