import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.document_storage import (
    DOCUMENT_STORAGE_DIRECTORY_ENV,
    DocumentStorage,
    InvalidDocumentFilename,
    StoredDocumentNotFound,
)


class DocumentStorageTests(unittest.TestCase):
    def test_saves_and_reads_originals_under_configured_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                os.environ,
                {DOCUMENT_STORAGE_DIRECTORY_ENV: directory},
            ):
                storage = DocumentStorage()
                path = storage.save("résumé.txt", b"Original text")

            self.assertEqual(storage.directory, Path(directory).resolve())
            self.assertEqual(path.parent, storage.directory)
            self.assertEqual(storage.read_bytes("résumé.txt"), b"Original text")

    def test_rejects_traversal_and_unsupported_filenames(self) -> None:
        invalid_names = (
            "../outside.txt",
            r"..\outside.txt",
            r"C:\private.txt",
            "NUL.txt",
            "report.exe",
            "trailing-dot.txt.",
            "control\nname.txt",
        )

        for filename in invalid_names:
            with self.subTest(filename=filename):
                with self.assertRaises(InvalidDocumentFilename):
                    DocumentStorage.validate_filename(filename)

    def test_rejects_missing_originals_and_deletes_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage = DocumentStorage(directory)

            with self.assertRaises(StoredDocumentNotFound):
                storage.get_path("missing.pdf")

            storage.delete("missing.pdf")
            stored_path = storage.save("manual.pdf", b"PDF bytes")
            storage.delete("manual.pdf")

            self.assertFalse(stored_path.exists())
            storage.delete("manual.pdf")


if __name__ == "__main__":
    unittest.main()
