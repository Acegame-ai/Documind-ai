"""Firebase Authentication verification and explicit local-development mode."""

import json
import os
from functools import lru_cache

import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import credentials
from fastapi import HTTPException, Request


DATABASE_URL_ENV = "DATABASE_URL"
LOCAL_OWNER_UID = "local-development"

FIREBASE_PROJECT_ID_ENV = "FIREBASE_PROJECT_ID"
FIREBASE_SERVICE_ACCOUNT_JSON_ENV = "FIREBASE_SERVICE_ACCOUNT_JSON"
ENVIRONMENT_ENV = "ENVIRONMENT"
ALLOW_LOCAL_DEV_AUTH_ENV = "ALLOW_LOCAL_DEV_AUTH"
LOCAL_DEV_OWNER_UID_ENV = "LOCAL_DEV_OWNER_UID"


@lru_cache(maxsize=1)
def _get_firebase_app():
    if firebase_admin._apps:
        return firebase_admin.get_app()

    service_account_json = os.environ.get(
        FIREBASE_SERVICE_ACCOUNT_JSON_ENV,
        "",
    ).strip()
    project_id = os.environ.get(FIREBASE_PROJECT_ID_ENV, "").strip()
    try:
        if service_account_json:
            service_account = json.loads(service_account_json)
            if not isinstance(service_account, dict):
                raise ValueError("Firebase service account JSON must be an object.")
            options = {"projectId": project_id} if project_id else None
            credential = credentials.Certificate(service_account)
            return firebase_admin.initialize_app(credential, options)

        if project_id:
            credential = credentials.ApplicationDefault()
            return firebase_admin.initialize_app(
                credential,
                {"projectId": project_id},
            )

        credential = credentials.ApplicationDefault()
        return firebase_admin.initialize_app(credential)
    except Exception as error:
        raise RuntimeError("Firebase Admin is not configured.") from error


def verify_firebase_admin_configuration() -> None:
    """Initialize Firebase Admin without exposing credentials or service data."""
    _get_firebase_app()


def _is_explicit_local_dev_mode() -> bool:
    return (
        os.environ.get(ENVIRONMENT_ENV, "").strip().lower() == "development"
        and os.environ.get(ALLOW_LOCAL_DEV_AUTH_ENV, "").strip().lower() == "true"
        and "RENDER" not in os.environ
        and os.environ.get(DATABASE_URL_ENV) is None
    )


def get_current_owner_uid(request: Request) -> str:
    """Require a verified Firebase bearer token in production or configured local mode."""
    if _is_explicit_local_dev_mode():
        local_uid = os.environ.get(
            LOCAL_DEV_OWNER_UID_ENV,
            LOCAL_OWNER_UID,
        ).strip()
        if local_uid:
            return local_uid

    authorization = request.headers.get("Authorization", "")
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    if DATABASE_URL_ENV not in os.environ:
        raise HTTPException(
            status_code=503,
            detail="Local authentication mode is not configured.",
        )

    try:
        app = _get_firebase_app()
        decoded = firebase_auth.verify_id_token(
            token.strip(),
            app=app,
            check_revoked=True,
        )
    except firebase_auth.InvalidIdTokenError:
        raise HTTPException(status_code=401, detail="Invalid authentication token.") from None
    except firebase_auth.ExpiredIdTokenError:
        raise HTTPException(status_code=401, detail="Authentication token expired.") from None
    except firebase_auth.RevokedIdTokenError:
        raise HTTPException(status_code=401, detail="Authentication token revoked.") from None
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Firebase authentication is not configured.",
        ) from None
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token.",
        ) from None

    uid = decoded.get("uid")
    if not isinstance(uid, str) or not uid.strip():
        raise HTTPException(status_code=401, detail="Invalid authentication token.")
    return uid
