from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

# The address syntax browsers accept in email inputs, with a required top-level domain.
EMAIL_PATTERN = r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+)+$"


def normalize_email(value: str) -> str:
    # Mail headers decode "=?utf-8?q?name?=" into another address.
    if '=?' in value:
        raise ValueError('Unsupported email address')
    return value.lower()


Email = Annotated[str, Field(max_length=254, pattern=EMAIL_PATTERN), AfterValidator(normalize_email)]
NewPassword = Annotated[str, Field(min_length=12, max_length=256)]


class Credentials(BaseModel):
    # Any printable ASCII: the sign-in name is a username or an email.
    username: str = Field(min_length=1, max_length=254, pattern=r'^[!-~]+$')
    password: str = Field(min_length=1, max_length=256)

    @field_validator('username')
    @classmethod
    def normalize(cls, value):
        return value.lower()


class UserCreate(Credentials):
    username: str = Field(min_length=1, max_length=80, pattern=r'^[a-zA-Z0-9_.@-]+$')
    password: NewPassword
    groups: list[str] = Field(default_factory=list, max_length=50)


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    active: bool | None = None
    groups: list[str] | None = Field(default=None, max_length=50)
    password: NewPassword | None = None


class Registration(BaseModel):
    email: Email
    password: NewPassword
    turnstile_token: str = Field(min_length=1, max_length=2048)


class PasswordResetRequest(BaseModel):
    email: Email


class EmailLink(BaseModel):
    token: str = Field(min_length=1, max_length=100)


class PasswordReset(EmailLink):
    password: NewPassword


class PasswordConfirmation(BaseModel):
    model_config = ConfigDict(extra='forbid')

    current_password: str = Field(min_length=1, max_length=256)


class AccountUpdate(PasswordConfirmation):
    email: Email | None = None
    password: NewPassword | None = None
