import pytest
from pydantic import ValidationError

from app.user import User


def test_user_valid():
    u = User(name="Ravi", email="Ravi@Example.com")
    assert u.email == "ravi@example.com"


def test_phone_is_optional():
    assert User(name="Asha", email="a@x.com").phone is None


def test_invalid_email_rejected():
    with pytest.raises(ValidationError):
        User(name="Ravi", email="not-an-email")


def test_name_is_stripped():
    assert User(name="  Ravi  ", email="r@x.com").name == "Ravi"
