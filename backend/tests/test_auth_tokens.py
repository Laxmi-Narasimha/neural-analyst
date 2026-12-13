"""Sign-in tokens: what is accepted and what is refused."""

from datetime import timedelta

import jwt
import pytest

from app.core.exceptions import AuthenticationException
from app.services.auth_service import JWTService, UserRole

SECRET = "a-test-secret-that-is-long-enough-for-hs256"


@pytest.fixture
def service():
    return JWTService(secret_key=SECRET, algorithm="HS256")


def test_an_access_token_round_trips(service):
    payload = service.decode_token(
        service.create_access_token("user-1", "a@example.com", UserRole.ANALYST)
    )
    assert (payload.sub, payload.email, payload.role) == (
        "user-1",
        "a@example.com",
        UserRole.ANALYST,
    )


def test_an_expired_token_is_refused(service):
    service.access_expire = timedelta(seconds=-1)
    token = service.create_access_token("user-1", "a@example.com", UserRole.ANALYST)
    with pytest.raises(AuthenticationException, match="expired"):
        service.decode_token(token)


def test_access_and_refresh_tokens_are_not_interchangeable(service):
    with pytest.raises(AuthenticationException):
        service.decode_token(service.create_refresh_token("user-1"))
    with pytest.raises(AuthenticationException):
        service.decode_refresh_token(
            service.create_access_token("user-1", "a@example.com", UserRole.ANALYST)
        )


@pytest.mark.parametrize("key, algorithm", [("x" * 40, "HS256"), (None, "none")])
def test_forged_tokens_are_refused(service, key, algorithm):
    claims = jwt.decode(
        service.create_access_token("user-1", "a@example.com", UserRole.ADMIN),
        SECRET,
        algorithms=["HS256"],
    )
    with pytest.raises(AuthenticationException, match="Invalid token"):
        service.decode_token(jwt.encode(claims, key, algorithm=algorithm))
    with pytest.raises(AuthenticationException, match="Invalid token"):
        service.decode_token("not-a-token")
