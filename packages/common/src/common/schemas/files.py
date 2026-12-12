"""References to uploaded files; access URLs are generated at read time."""
from uuid import UUID

from pydantic import AwareDatetime, BaseModel


class FileReference(BaseModel):
    id: UUID
    timestamp: AwareDatetime
    bucket: str
    key: str
