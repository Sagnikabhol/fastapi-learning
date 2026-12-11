
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base

# SQLite database location
DATABASE_URL = "sqlite:///./employees.db"

# Create database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

# Create database session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for database models
Base = declarative_base()


def ensure_resume_schema():
    """Ensure incremental columns exist on existing SQLite tables."""
    with engine.begin() as conn:
        cols = [
            row[1]
            for row in conn.execute(text("PRAGMA table_info(resumes)")).fetchall()
        ]
        if cols and "employee_id" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE resumes "
                    "ADD COLUMN employee_id INTEGER REFERENCES employees(id) ON DELETE SET NULL"
                )
            )


# Dependency to provide database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
