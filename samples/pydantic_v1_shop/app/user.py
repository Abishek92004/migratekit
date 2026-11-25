from typing import Optional

from pydantic import BaseModel, validator


class User(BaseModel):
    name: str
    email: str
    phone: Optional[str]

    @validator("email")
    def email_must_have_at(cls, v):
        if "@" not in v:
            raise ValueError("invalid email")
        return v.lower()

    class Config:
        anystr_strip_whitespace = True
