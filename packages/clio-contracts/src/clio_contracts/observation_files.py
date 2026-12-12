"""Immutable observation original metadata."""
from common.schemas.files import FileReference
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class RawObservationFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    observation: str = Field(min_length=1)
    observed_at: AwareDatetime
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_product: str
    file: FileReference
    source_updated_at: AwareDatetime | None = None


