import asyncio
from unittest import mock

from fastapi import HTTPException

from server.endpoints.auth_endpoints import (
    RegisterRequest,
    ResendVerificationRequest,
    register_user,
    registration_status,
    resend_verification,
)


class _Query:
    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return None


class _Database:
    def query(self, model):
        return _Query()


def _expect_gone(coro):
    try:
        asyncio.run(coro)
    except HTTPException as exc:
        assert exc.status_code == 410
    else:
        raise AssertionError("expected 410 Gone — independent auth is retired")


def test_register_is_gone_google_only():
    payload = RegisterRequest(username="new-user", email="new@example.com", password="secret1")
    environment = {
        "SUPABASE_URL": "https://example.supabase.co",
        "SUPABASE_ANON_KEY": "public-key",
        "ALLOW_LOCAL_REGISTRATION_FALLBACK": "true",
    }

    with mock.patch.dict("os.environ", environment, clear=True):
        _expect_gone(register_user(payload, db=_Database()))


def test_resend_verification_is_gone_google_only():
    environment = {
        "SUPABASE_URL": "https://example.supabase.co",
        "SUPABASE_ANON_KEY": "public-key",
    }

    with mock.patch.dict("os.environ", environment, clear=True):
        _expect_gone(resend_verification(ResendVerificationRequest(email="new@example.com")))


def test_registration_status_reports_google_only():
    with mock.patch.dict("os.environ", {"ALLOW_LOCAL_REGISTRATION_FALLBACK": "true"}, clear=True):
        result = asyncio.run(registration_status())

    assert result["account_registration_available"] is False
    assert result["email_registration_configured"] is False
    assert result["local_registration_fallback_enabled"] is False
    assert result["google_signin_only"] is True
