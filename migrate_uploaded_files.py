
import sqlite3
import shutil
from pathlib import Path
from uuid import uuid4

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "employees.db"
BACKUP_PATH = BASE_DIR / "employees_backup.db"
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Create backup if it does not already exist
if not BACKUP_PATH.exists():
    shutil.copy2(DB_PATH, BACKUP_PATH)
    print("Database backup created.")

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row

try:
    columns = conn.execute(
        "PRAGMA table_info(uploaded_files)"
    ).fetchall()

    column_names = [column["name"] for column in columns]

    if "file_data" not in column_names:
        print("Old file_data column not found.")
        print("Your table may already be migrated.")
        raise SystemExit

    # Read all old file records
    old_records = conn.execute(
        "SELECT * FROM uploaded_files"
    ).fetchall()

    migrated_records = []

    for record in old_records:
        original_name = Path(
            record["original_filename"] or "uploaded_file"
        ).name

        extension = Path(original_name).suffix.lower() or ".bin"

        stored_filename = f"{uuid4().hex}{extension}"
        file_path = UPLOAD_DIR / stored_filename

        # Move old BLOB data into the uploads folder
        file_data = record["file_data"]

        if file_data is None:
            file_data = b""

        with open(file_path, "wb") as output_file:
            output_file.write(file_data)

        migrated_records.append({
            "id": record["id"],
            "original_filename": original_name,
            "stored_filename": stored_filename,
            "file_path": str(file_path),
            "file_size": len(file_data),
            "content_type": record["content_type"]
        })

    # Rebuild the table with the new structure
    conn.execute("""
        CREATE TABLE uploaded_files_new (
            id INTEGER PRIMARY KEY,
            original_filename VARCHAR NOT NULL,
            stored_filename VARCHAR NOT NULL UNIQUE,
            file_path VARCHAR NOT NULL,
            file_size INTEGER NOT NULL,
            content_type VARCHAR
        )
    """)

    for record in migrated_records:
        conn.execute("""
            INSERT INTO uploaded_files_new (
                id,
                original_filename,
                stored_filename,
                file_path,
                file_size,
                content_type
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record["id"],
            record["original_filename"],
            record["stored_filename"],
            record["file_path"],
            record["file_size"],
            record["content_type"]
        ))

    conn.execute("DROP TABLE uploaded_files")

    conn.execute("""
        ALTER TABLE uploaded_files_new
        RENAME TO uploaded_files
    """)

    conn.commit()

    print("Migration completed successfully!")
    print("Old file records:", len(old_records))
    print("Files moved to:", UPLOAD_DIR)

    print("\nNew database structure:")

    new_columns = conn.execute(
        "PRAGMA table_info(uploaded_files)"
    ).fetchall()

    for column in new_columns:
        print(column["name"])

except Exception:
    conn.rollback()
    print("Migration failed. Database transaction rolled back.")
    raise

finally:
    conn.close()
