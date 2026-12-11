
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from .models import OperationLog
from .user_models import User


def log_operation(
    db: Session,
    action: str,
    entity_type: str,
    entity_id: int | None,
    reason: str | None,
    current_user: User,
    operation_status: str,
    details: str | None = None
):
    log_entry = OperationLog(
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        reason=reason,
        performed_by=current_user.email,
        status=operation_status,
        details=details,
        created_at=datetime.now(timezone.utc).isoformat()
    )

    db.add(log_entry)
    db.flush()

    return log_entry
