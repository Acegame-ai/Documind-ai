import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from app.auth import (
    ALLOW_LOCAL_DEV_AUTH_ENV,
    DATABASE_URL_ENV,
    ENVIRONMENT_ENV,
    LOCAL_DEV_OWNER_UID_ENV,
    get_current_owner_uid,
)


def make_request(authorization=None):
    headers = []
    if authorization is not None:
        headers.append((b"authorization", authorization.encode("latin-1")))
    scope = {
        "type": "http",
        "headers": headers,
        "method": "GET",
        "path": "/documents",
        "query_string": b"",
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "scheme": "http",
    }
    return Request(scope)


class FirebaseAuthTests(unittest.TestCase):
    def test_missing_token_is_401_in_production(self):
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
            },
            clear=True,
        ):
            with self.assertRaises(HTTPException) as error:
                get_current_owner_uid(make_request())

        self.assertEqual(error.exception.status_code, 401)

    def test_valid_token_returns_verified_uid(self):
        fake_app = object()
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
            },
            clear=True,
        ), patch("app.auth._get_firebase_app", return_value=fake_app), patch(
            "app.auth.firebase_auth.verify_id_token",
            return_value={"uid": "firebase-user-a"},
        ):
            uid = get_current_owner_uid(
                make_request("Bearer valid-token")
            )

        self.assertEqual(uid, "firebase-user-a")

    def test_invalid_token_is_401(self):
        from firebase_admin import auth as firebase_auth

        fake_app = object()
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
            },
            clear=True,
        ), patch("app.auth._get_firebase_app", return_value=fake_app), patch(
            "app.auth.firebase_auth.verify_id_token",
            side_effect=firebase_auth.InvalidIdTokenError("invalid"),
        ):
            with self.assertRaises(HTTPException) as error:
                get_current_owner_uid(make_request("Bearer invalid-token"))

        self.assertEqual(error.exception.status_code, 401)

    def test_expired_and_revoked_tokens_are_401(self):
        from firebase_admin import auth as firebase_auth

        fake_app = object()
        for exception in (
            firebase_auth.ExpiredIdTokenError("expired", Exception("expired")),
            firebase_auth.RevokedIdTokenError("revoked"),
        ):
            with patch.dict(
                os.environ,
                {
                    DATABASE_URL_ENV:
                        "postgresql://db.example/postgres?sslmode=require",
                },
                clear=True,
            ), patch("app.auth._get_firebase_app", return_value=fake_app), patch(
                "app.auth.firebase_auth.verify_id_token",
                side_effect=exception,
            ):
                with self.assertRaises(HTTPException) as error:
                    get_current_owner_uid(make_request("Bearer rejected-token"))

            self.assertEqual(error.exception.status_code, 401)

    def test_missing_firebase_configuration_is_503_not_bypass(self):
        with patch.dict(
            os.environ,
            {
                DATABASE_URL_ENV:
                    "postgresql://db.example/postgres?sslmode=require",
            },
            clear=True,
        ), patch(
            "app.auth._get_firebase_app",
            side_effect=RuntimeError("not configured"),
        ):
            with self.assertRaises(HTTPException) as error:
                get_current_owner_uid(make_request("Bearer any-token"))

        self.assertEqual(error.exception.status_code, 503)

    def test_explicit_local_bypass_requires_exact_isolated_flags(self):
        with patch.dict(
            os.environ,
            {
                ENVIRONMENT_ENV: "development",
                ALLOW_LOCAL_DEV_AUTH_ENV: "true",
                LOCAL_DEV_OWNER_UID_ENV: "local-owner",
            },
            clear=True,
        ):
            uid = get_current_owner_uid(make_request())

        self.assertEqual(uid, "local-owner")

    def test_local_bypass_is_disabled_in_render_or_production_database_mode(self):
        production_env = {
            ENVIRONMENT_ENV: "development",
            ALLOW_LOCAL_DEV_AUTH_ENV: "true",
            LOCAL_DEV_OWNER_UID_ENV: "local-owner",
            DATABASE_URL_ENV:
                "postgresql://db.example/postgres?sslmode=require",
            "RENDER": "true",
        }
        with patch.dict(os.environ, production_env, clear=True):
            with self.assertRaises(HTTPException) as error:
                get_current_owner_uid(make_request())

        self.assertEqual(error.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
