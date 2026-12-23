import os
import unittest
from unittest.mock import Mock, patch

import httpx

from app.document_storage import (
    DocumentStorageError,
    InvalidDocumentFilename,
    StoredDocumentNotFound,
)
from app.supabase_storage import (
    DEFAULT_STORAGE_BUCKET,
    SUPABASE_SERVICE_ROLE_KEY_ENV,
    SUPABASE_STORAGE_BUCKET_ENV,
    SUPABASE_URL_ENV,
    SupabaseDocumentStorage,
    SupabaseStorageConfigurationError,
    SupabaseStorageSettings,
)


ENVIRONMENT = {
    SUPABASE_URL_ENV: "https://project.example.supabase.co",
    SUPABASE_SERVICE_ROLE_KEY_ENV: "test-service-role-secret",
}


class SupabaseStorageSettingsTests(unittest.TestCase):
    def test_reads_backend_only_storage_configuration(self):
        with patch.dict(os.environ, ENVIRONMENT, clear=True):
            settings = SupabaseStorageSettings.from_environment()

        self.assertEqual(settings.project_url, ENVIRONMENT[SUPABASE_URL_ENV])
        self.assertEqual(settings.bucket, DEFAULT_STORAGE_BUCKET)
        self.assertNotIn(
            "test-service-role-secret",
            repr(settings),
        )

    def test_rejects_missing_or_invalid_storage_configuration(self):
        invalid_environments = (
            {},
            {**ENVIRONMENT, SUPABASE_SERVICE_ROLE_KEY_ENV: ""},
            {**ENVIRONMENT, SUPABASE_URL_ENV: "http://project.example"},
            {**ENVIRONMENT, SUPABASE_STORAGE_BUCKET_ENV: "../public"},
        )
        for environment in invalid_environments:
            with self.subTest(environment=environment), patch.dict(
                os.environ,
                environment,
                clear=True,
            ):
                with self.assertRaises(SupabaseStorageConfigurationError):
                    SupabaseStorageSettings.from_environment()


class SupabaseDocumentStorageTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.settings = SupabaseStorageSettings(
            project_url=ENVIRONMENT[SUPABASE_URL_ENV],
            service_role_key=ENVIRONMENT[SUPABASE_SERVICE_ROLE_KEY_ENV],
            bucket="private-documents",
        )
        self.storage = SupabaseDocumentStorage(self.settings, self.client)
        self.path = self.storage.object_path(
            "firebase-user-a",
            "f9378c67-9624-4888-8a5a-d7a10257080e",
            "annual report.pdf",
        )

    @staticmethod
    def response(content=b"ok", status=200):
        response = Mock()
        response.content = content
        response.status_code = status
        response.json.return_value = {"public": False}
        response.raise_for_status.return_value = None
        return response

    def test_upload_uses_unique_owner_path_and_private_backend_credentials(self):
        self.client.get.return_value = self.response()
        self.client.post.return_value = self.response()

        returned_path = self.storage.save(
            "annual report.pdf",
            b"pdf bytes",
            owner_uid="firebase-user-a",
            storage_path=self.path,
        )

        args, kwargs = self.client.post.call_args
        self.assertEqual(returned_path, self.path)
        self.assertEqual(
            args[0],
            "https://project.example.supabase.co/storage/v1/object/"
            "private-documents/firebase-user-a/"
            "f9378c67-9624-4888-8a5a-d7a10257080e/annual%20report.pdf",
        )
        self.assertEqual(kwargs["content"], b"pdf bytes")
        self.assertEqual(
            kwargs["headers"]["Authorization"],
            "Bearer test-service-role-secret",
        )
        self.assertEqual(
            kwargs["headers"]["apikey"],
            "test-service-role-secret",
        )
        self.assertEqual(kwargs["headers"]["x-upsert"], "false")

    def test_reads_and_deletes_only_owner_scoped_object_paths(self):
        self.client.get.side_effect = [
            self.response(),
            self.response(b"original bytes"),
            self.response(),
        ]
        self.client.delete.return_value = self.response()

        content = self.storage.read_bytes(
            self.path,
            owner_uid="firebase-user-a",
        )
        self.storage.delete(self.path, owner_uid="firebase-user-a")

        self.assertEqual(content, b"original bytes")
        self.assertEqual(self.client.get.call_count, 3)
        self.assertIn("/storage/v1/bucket/private-documents",
                      self.client.get.call_args_list[0].args[0])
        self.assertIn("/storage/v1/object/private-documents/",
                      self.client.get.call_args_list[1].args[0])

    def test_rejects_cross_user_paths_before_network_access(self):
        with self.assertRaises(InvalidDocumentFilename):
            self.storage.read_bytes(self.path, owner_uid="firebase-user-b")
        with self.assertRaises(InvalidDocumentFilename):
            self.storage.delete(self.path, owner_uid="firebase-user-b")

        self.client.get.assert_not_called()
        self.client.delete.assert_not_called()

    def test_reports_missing_objects_and_upload_or_delete_failures(self):
        self.client.get.side_effect = [
            self.response(),
            self.response(status=404),
        ]
        with self.assertRaises(StoredDocumentNotFound):
            self.storage.read_bytes(self.path, owner_uid="firebase-user-a")

        self.client.get.side_effect = None
        self.client.get.return_value = self.response()
        failed_response = self.response(status=500)
        failed_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "sensitive response body",
            request=httpx.Request("POST", "https://storage.example"),
            response=httpx.Response(500),
        )
        self.client.get.return_value = self.response()
        self.client.post.return_value = failed_response
        with self.assertRaises(DocumentStorageError):
            self.storage.save(
                "annual report.pdf",
                b"pdf bytes",
                owner_uid="firebase-user-a",
                storage_path=self.path,
            )

        self.client.get.return_value = self.response()
        self.client.delete.return_value = failed_response
        with self.assertRaises(DocumentStorageError):
            self.storage.delete(self.path, owner_uid="firebase-user-a")

    def test_does_not_log_or_include_service_role_credentials_in_errors(self):
        self.client.get.side_effect = httpx.ConnectError(
            "request failed",
            request=httpx.Request("GET", "https://storage.example"),
        )

        with self.assertRaises(DocumentStorageError) as raised:
            self.storage.read_bytes(self.path, owner_uid="firebase-user-a")

        self.assertNotIn("test-service-role-secret", str(raised.exception))

    def test_refuses_to_access_objects_when_bucket_is_public(self):
        public_bucket = self.response()
        public_bucket.json.return_value = {"public": True}
        self.client.get.return_value = public_bucket

        with self.assertRaises(DocumentStorageError):
            self.storage.read_bytes(self.path, owner_uid="firebase-user-a")

        self.client.get.assert_called_once()
        self.client.post.assert_not_called()
        self.client.delete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
