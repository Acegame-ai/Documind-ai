import os
import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from app.database import (
    DATABASE_POOL_MAX_SIZE_ENV,
    DATABASE_POOL_MIN_SIZE_ENV,
    DATABASE_POOL_TIMEOUT_ENV,
    DATABASE_URL_ENV,
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    DatabaseSettings,
    PostgresDatabase,
    get_database,
)


VALID_DATABASE_URL = (
    "postgresql://documind:example-password@db.example.supabase.co:5432/postgres"
    "?sslmode=require"
)


class DatabaseSettingsTests(unittest.TestCase):
    def test_missing_database_url_keeps_local_storage_mode(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(DatabaseSettings.from_environment())

    def test_reads_postgres_url_and_pool_settings(self) -> None:
        environment = {
            DATABASE_URL_ENV: VALID_DATABASE_URL,
            DATABASE_POOL_MIN_SIZE_ENV: "2",
            DATABASE_POOL_MAX_SIZE_ENV: "8",
            DATABASE_POOL_TIMEOUT_ENV: "4.5",
        }

        with patch.dict(os.environ, environment, clear=True):
            settings = DatabaseSettings.from_environment()

        self.assertIsNotNone(settings)
        self.assertEqual(settings.dsn, VALID_DATABASE_URL)
        self.assertEqual(settings.min_pool_size, 2)
        self.assertEqual(settings.max_pool_size, 8)
        self.assertEqual(settings.timeout_seconds, 4.5)
        self.assertNotIn("example-password", repr(settings))

    def test_rejects_empty_or_non_postgres_database_urls(self) -> None:
        invalid_urls = (
            "",
            " ",
            "https://example.com/db",
            "postgresql:///",
            "postgresql://user:pass@db.example.com/postgres",
            "postgresql://user:pass@db.example.com/postgres?sslmode=prefer",
        )
        for value in invalid_urls:
            with self.subTest(value=value), patch.dict(
                os.environ,
                {DATABASE_URL_ENV: value},
                clear=True,
            ):
                with self.assertRaises(DatabaseConfigurationError):
                    DatabaseSettings.from_environment()

    def test_rejects_invalid_pool_configuration(self) -> None:
        invalid_environments = (
            {DATABASE_POOL_MIN_SIZE_ENV: "zero"},
            {DATABASE_POOL_MIN_SIZE_ENV: "0"},
            {
                DATABASE_POOL_MIN_SIZE_ENV: "3",
                DATABASE_POOL_MAX_SIZE_ENV: "2",
            },
            {DATABASE_POOL_TIMEOUT_ENV: "not-a-number"},
            {DATABASE_POOL_TIMEOUT_ENV: "nan"},
            {DATABASE_POOL_TIMEOUT_ENV: "0"},
        )

        for overrides in invalid_environments:
            with self.subTest(overrides=overrides), patch.dict(
                os.environ,
                {DATABASE_URL_ENV: VALID_DATABASE_URL, **overrides},
                clear=True,
            ):
                with self.assertRaises(DatabaseConfigurationError):
                    DatabaseSettings.from_environment()

    def test_get_database_does_not_create_pool_without_database_url(self) -> None:
        get_database.cache_clear()
        self.addCleanup(get_database.cache_clear)

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_database())


class PostgresDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DatabaseSettings(dsn=VALID_DATABASE_URL)
        self.pool_patcher = patch("app.database.ConnectionPool")
        self.pool_factory = self.pool_patcher.start()
        self.addCleanup(self.pool_patcher.stop)
        self.pool = self.pool_factory.return_value

    def test_opens_bounded_pool_and_returns_connections_safely(self) -> None:
        database = PostgresDatabase(self.settings)
        connection = Mock()
        self.pool.connection.return_value.__enter__.return_value = connection

        with database.connection() as borrowed:
            self.assertIs(borrowed, connection)

        self.pool_factory.assert_called_once_with(
            conninfo=VALID_DATABASE_URL,
            min_size=1,
            max_size=5,
            timeout=10.0,
            open=False,
        )
        self.pool.open.assert_called_once_with(wait=True, timeout=10.0)
        self.pool.connection.assert_called_once_with()
        self.pool.close.assert_not_called()
        database.close()
        self.pool.close.assert_called_once_with()

    def test_wraps_connection_configuration_failures_without_leaking_dsn(self) -> None:
        self.pool.open.side_effect = OperationalError(
            f"connection failed for {VALID_DATABASE_URL}"
        )

        with self.assertRaises(DatabaseConnectionError) as raised:
            PostgresDatabase(self.settings)

        self.assertNotIn("example-password", str(raised.exception))
        self.pool.close.assert_called_once_with()

    def test_wraps_pool_timeouts_without_leaking_details(self) -> None:
        database = PostgresDatabase(self.settings)
        self.pool.connection.side_effect = PoolTimeout(
            f"timed out for {VALID_DATABASE_URL}"
        )

        with self.assertRaises(DatabaseOperationError) as raised:
            with database.connection():
                self.fail("A timed-out pool should not yield a connection.")

        self.assertNotIn("example-password", str(raised.exception))


class DatabaseSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = (
            Path(__file__).resolve().parents[1]
            / "migrations"
            / "001_initial_schema.sql"
        ).read_text(encoding="utf-8")

    def test_schema_has_required_tables_and_384_dimensional_pgvector(self) -> None:
        for table_name in (
            "profiles",
            "documents",
            "document_chunks",
            "conversations",
            "messages",
        ):
            with self.subTest(table=table_name):
                self.assertRegex(
                    self.schema,
                    rf"CREATE TABLE IF NOT EXISTS {table_name}\s*\(",
                )

        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", self.schema)
        self.assertRegex(self.schema, r"embedding\s+extensions\.vector\(384\)")

    def test_owned_tables_have_owner_scoped_cascading_relationships(self) -> None:
        for table_name in (
            "documents",
            "document_chunks",
            "conversations",
            "messages",
        ):
            with self.subTest(table=table_name):
                declaration = re.search(
                    rf"CREATE TABLE IF NOT EXISTS {table_name}\s*\((.*?)\n\);",
                    self.schema,
                    flags=re.DOTALL,
                )
                self.assertIsNotNone(declaration)
                self.assertRegex(declaration.group(1), r"\bowner_uid\s+TEXT\b")
                self.assertIn("ON DELETE CASCADE", declaration.group(1))

        self.assertEqual(self.schema.count("ENABLE ROW LEVEL SECURITY"), 5)
        self.assertIn("UNIQUE (owner_uid, document_id)", self.schema)
        self.assertIn("UNIQUE (owner_uid, conversation_id, position)", self.schema)


if __name__ == "__main__":
    unittest.main()
