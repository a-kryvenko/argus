from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Kind = Literal['storm', 'cme', 'wind']
Kinds = Annotated[list[Kind], Field(max_length=3), AfterValidator(lambda kinds: list(dict.fromkeys(kinds)))]


class EmailChoice(BaseModel):
    model_config = ConfigDict(extra='forbid')

    kinds: Kinds


class DeviceChoice(BaseModel):
    """A browser's push subscription. The keys are base64url values of 65 and 16 bytes."""
    model_config = ConfigDict(extra='forbid')

    endpoint: str = Field(min_length=1, max_length=1024)
    p256dh: str = Field(pattern=r'^[A-Za-z0-9_-]{87}$')
    auth: str = Field(pattern=r'^[A-Za-z0-9_-]{22}$')
    name: str = Field(min_length=1, max_length=80)
    kinds: Kinds
