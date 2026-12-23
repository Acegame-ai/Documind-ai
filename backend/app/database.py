"""Server-side PostgreSQL connection configuration and pooling."""

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

from psycopg import Connection, Error as PsycopgError
from psycopg_pool import ConnectionPool, PoolTimeout


DATABASE_URL_ENV = "DATABASE_URL"
DATABASE_POOL_MIN_SIZE_ENV = "DATABASE_POOL_MIN_SIZE"
DATABASE_POOL_MAX_SIZE_ENV = "DATABASE_POOL_MAX_SIZE"
DATABASE_POOL_TIMEOUT_ENV = "DATABASE_POOL_TIMEOUT_SECONDS"

DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 5
DEFAULT_POOL_TIMEOUT_SECONDS = 10.0


class DatabaseConfigurationError(RuntimeError):
    """Raised when PostgreSQL environment configuration is invalid."""


class DatabaseConnectionError(RuntimeError):
    """Raised when a PostgreSQL connection cannot be established."""


class DatabaseOperationError(RuntimeError):
    """Raised when a PostgreSQL operation fails."""


@dataclass(frozen=True)
class DatabaseSettings:
    """Validated PostgreSQL connection settings loaded from the environment."""

    dsn: str = field(repr=False)
    min_pool_size: int = DEFAULT_POOL_MIN_SIZE
    max_pool_size: int = DEFAULT_POOL_MAX_SIZE
    timeout_seconds: float = DEFAULT_POOL_TIMEOUT_SECONDS

    @classmethod
    def from_environment(cls) -> "DatabaseSettings | None":
        """Return settings when PostgreSQL is configured, else keep local mode."""
        dsn = os.environ.get(DATABASE_URL_ENV)
        if dsn is None:
            return None
        if not dsn.strip():
            raise DatabaseConfigurationError(
                f"{DATABASE_URL_ENV} must not be empty when set."
            )

        parsed_dsn = urlsplit(dsn)
        if (
            parsed_dsn.scheme not in {"postgres", "postgresql"}
            or not parsed_dsn.hostname
            or not parsed_dsn.path.strip("/")
        ):
            raise DatabaseConfigurationError(
                f"{DATABASE_URL_ENV} must be a PostgreSQL connection URL."
            )
        sslmodes = parse_qs(parsed_dsn.query).get("sslmode", [])
        if not sslmodes or sslmodes[-1] not in {
            "require",
            "verify-ca",
            "verify-full",
        }:
            raise DatabaseConfigurationError(
                f"{DATABASE_URL_ENV} must require TLS with sslmode=require, "
                "verify-ca, or verify-full."
            )

        min_pool_size = _read_integer(
            DATABASE_POOL_MIN_SIZE_ENV,
            DEFAULT_POOL_MIN_SIZE,
            minimum=1,
        )
        max_pool_size = _read_integer(
            DATABASE_POOL_MAX_SIZE_ENV,
            DEFAULT_POOL_MAX_SIZE,
            minimum=1,
        )
        if max_pool_size < min_pool_size:
            raise DatabaseConfigurationError(
                f"{DATABASE_POOL_MAX_SIZE_ENV} must be greater than or equal to "
                f"{DATABASE_POOL_MIN_SIZE_ENV}."
            )

        timeout_value = os.environ.get(
            DATABASE_POOL_TIMEOUT_ENV,
            str(DEFAULT_POOL_TIMEOUT_SECONDS),
        )
        try:
            timeout_seconds = float(timeout_value)
        except ValueError as error:
            raise DatabaseConfigurationError(
                f"{DATABASE_POOL_TIMEOUT_ENV} must be a positive number."
            ) from error
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise DatabaseConfigurationError(
                f"{DATABASE_POOL_TIMEOUT_ENV} must be a positive number."
            )

        return cls(
            dsn=dsn,
            min_pool_size=min_pool_size,
            max_pool_size=max_pool_size,
            timeout_seconds=timeout_seconds,
        )


class PostgresDatabase:
    """Own a bounded connection pool; callers scope queries to verified users."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._pool: ConnectionPool[Connection] = ConnectionPool(
            conninfo=settings.dsn,
            min_size=settings.min_pool_size,
            max_size=settings.max_pool_size,
            timeout=settings.timeout_seconds,
            open=False,
        )
        try:
            self._pool.open(wait=True, timeout=settings.timeout_seconds)
        except (PsycopgError, PoolTimeout):
            self._pool.close()
            raise DatabaseConnectionError(
                "Could not establish a PostgreSQL database connection."
            ) from None

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        """Borrow a pooled connection with commit/rollback managed by the pool."""
        try:
            with self._pool.connection() as connection:
                yield connection
        except (PsycopgError, PoolTimeout):
            raise DatabaseOperationError(
                "A PostgreSQL database operation failed."
            ) from None

    def close(self) -> None:
        """Close the pool during process shutdown."""
        self._pool.close()


@lru_cache(maxsize=1)
def get_database() -> PostgresDatabase | None:
    """Return one process-wide pool, or None when using local storage."""
    settings = DatabaseSettings.from_environment()
    if settings is None:
        return None
    return PostgresDatabase(settings)


def _read_integer(name: str, default: int, minimum: int) -> int:
    value = os.environ.get(name, str(default))
    try:
        parsed_value = int(value)
    except ValueError as error:
        raise DatabaseConfigurationError(
            f"{name} must be an integer greater than or equal to {minimum}."
        ) from error
    if parsed_value < minimum:
        raise DatabaseConfigurationError(
            f"{name} must be an integer greater than or equal to {minimum}."
        )
    return parsed_value
