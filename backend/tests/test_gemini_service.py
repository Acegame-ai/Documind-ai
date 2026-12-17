import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.genai.errors import APIError
from httpx import ConnectError, Request

from app.gemini_service import (
    API_KEY_ENV,
    DEFAULT_MODEL_NAME,
    MODEL_ENV,
    NO_CONTEXT_ANSWER,
    GeminiConfigurationError,
    GeminiServiceError,
    generate_answer,
    generate_document_summary,
)


class RetrievedChunk:
    def __init__(self, text: str, metadata: dict[str, object]) -> None:
        self.text = text
        self.metadata = metadata


class GenerateAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.client.models.generate_content.return_value = SimpleNamespace(
            text="The answer is 42. [Source: report.pdf, page 2]"
        )
        self.client_factory = patch(
            "app.gemini_service.genai.Client", return_value=self.client
        )
        self.mock_client_factory = self.client_factory.start()
        self.addCleanup(self.client_factory.stop)
        self.environment = patch.dict(os.environ, {API_KEY_ENV: "test-key"}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_sends_question_and_source_referenced_context_to_gemini(self) -> None:
        context = [
            RetrievedChunk(
                "The answer is 42.",
                {"filename": "report.pdf", "page_number": 2},
            )
        ]

        answer = generate_answer("What is the answer?", context)

        self.assertEqual(answer, "The answer is 42. [Source: report.pdf, page 2]")
        self.mock_client_factory.assert_called_once_with(api_key="test-key")
        call = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], DEFAULT_MODEL_NAME)
        self.assertIn("[Source: report.pdf, page 2]", call["contents"])
        self.assertIn("The answer is 42.", call["contents"])
        self.assertIn("using only the supplied document context", call["contents"])
        self.assertIn("Do not guess", call["contents"])
        self.assertIn("Do not invent or alter source references", call["contents"])

    def test_generate_document_summary_uses_structured_grounding_prompt(self) -> None:
        self.client.models.generate_content.return_value = SimpleNamespace(
            text=(
                "**Overview:** The report covers 2026 growth.\n"
                "**Key points:**\n- Growth increased by 15%. "
                "[Source: report.pdf, page 2]"
            )
        )

        summary = generate_document_summary(
            "report.pdf",
            "[Source: report.pdf, page 2]\nGrowth increased by 15%.",
        )

        self.assertIn("15%", summary)
        prompt = self.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("Never invent facts", prompt)
        self.assertIn("overlapping chunks", prompt)
        self.assertIn("**Overview:**", prompt)
        self.assertIn("[Source: report.pdf, page 2]", prompt)

    def test_generate_document_summary_rejects_empty_response(self) -> None:
        self.client.models.generate_content.return_value = SimpleNamespace(text=" ")

        with self.assertRaises(GeminiServiceError):
            generate_document_summary("report.pdf", "[Source: report.pdf, page 1]\nText")

    def test_uses_configured_model_from_environment(self) -> None:
        os.environ[MODEL_ENV] = "custom-gemini-model"

        generate_answer(
            "What is in this document?",
            [RetrievedChunk("Document text", {"filename": "notes.docx"})],
        )

        self.assertEqual(
            self.client.models.generate_content.call_args.kwargs["model"],
            "custom-gemini-model",
        )
        contents = self.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("[Source: notes.docx]", contents)

    def test_returns_fallback_without_call_when_context_is_empty(self) -> None:
        answer = generate_answer("Question?", [])

        self.assertEqual(answer, NO_CONTEXT_ANSWER)
        self.mock_client_factory.assert_not_called()

    def test_requires_an_api_key_when_context_is_available(self) -> None:
        del os.environ[API_KEY_ENV]

        with self.assertLogs("app.gemini_service", level="ERROR") as captured:
            with self.assertRaises(GeminiConfigurationError):
                generate_answer(
                    "Question?",
                    [RetrievedChunk("Document text", {"filename": "report.pdf"})],
                )

        self.mock_client_factory.assert_not_called()
        self.assertIn("GeminiConfigurationError", "\n".join(captured.output))
        self.assertIn(API_KEY_ENV, "\n".join(captured.output))
        self.assertNotIn("test-key", "\n".join(captured.output))

    def test_rejects_empty_question_and_invalid_context(self) -> None:
        with self.assertRaises(ValueError):
            generate_answer("  ", [])
        with self.assertRaises(TypeError):
            generate_answer(
                "Question?",
                "not a context sequence",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            generate_answer(
                "Question?",
                [RetrievedChunk("Text without filename", {})],
            )
        self.mock_client_factory.assert_not_called()

    def test_rejects_empty_configured_model_name(self) -> None:
        os.environ[MODEL_ENV] = "  "

        with self.assertRaises(GeminiConfigurationError):
            generate_answer(
                "Question?",
                [RetrievedChunk("Document text", {"filename": "report.pdf"})],
            )

        self.mock_client_factory.assert_not_called()

    def test_wraps_gemini_api_errors(self) -> None:
        self.client.models.generate_content.side_effect = APIError(
            503, {"message": "service unavailable"}
        )

        with self.assertLogs("app.gemini_service", level="WARNING") as captured:
            with self.assertRaises(GeminiServiceError):
                generate_answer(
                    "Question?",
                    [RetrievedChunk("Document text", {"filename": "report.pdf"})],
                )

        self.assertIn("exception_type=APIError", "\n".join(captured.output))
        self.assertIn("status_code=503", "\n".join(captured.output))
        self.assertNotIn("test-key", "\n".join(captured.output))

    def test_wraps_quota_errors_with_safe_status_logging(self) -> None:
        self.client.models.generate_content.side_effect = APIError(
            429,
            {"error": {"message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )

        with self.assertLogs("app.gemini_service", level="WARNING") as captured:
            with self.assertRaises(GeminiServiceError):
                generate_answer(
                    "Question?",
                    [RetrievedChunk("Document text", {"filename": "report.pdf"})],
                )

        log_output = "\n".join(captured.output)
        self.assertIn("status_code=429", log_output)
        self.assertNotIn("quota exceeded", log_output)
        self.assertNotIn("test-key", log_output)

    def test_wraps_invalid_model_api_error_with_status_logging(self) -> None:
        self.client.models.generate_content.side_effect = APIError(
            404,
            {"error": {"message": "model not found", "status": "NOT_FOUND"}},
        )

        with self.assertLogs("app.gemini_service", level="WARNING") as captured:
            with self.assertRaises(GeminiServiceError):
                generate_answer(
                    "Question?",
                    [RetrievedChunk("Document text", {"filename": "report.pdf"})],
                )

        log_output = "\n".join(captured.output)
        self.assertIn("status_code=404", log_output)
        self.assertNotIn("model not found", log_output)
        self.assertNotIn("test-key", log_output)

    def test_wraps_network_errors_with_safe_logging(self) -> None:
        self.client.models.generate_content.side_effect = ConnectError(
            "connection failed",
            request=Request("POST", "https://generativelanguage.googleapis.com"),
        )

        with self.assertLogs("app.gemini_service", level="WARNING") as captured:
            with self.assertRaises(GeminiServiceError):
                generate_answer(
                    "Question?",
                    [RetrievedChunk("Document text", {"filename": "report.pdf"})],
                )

        log_output = "\n".join(captured.output)
        self.assertIn("exception_type=ConnectError", log_output)
        self.assertNotIn("connection failed", log_output)
        self.assertNotIn("test-key", log_output)

    def test_rejects_empty_gemini_response(self) -> None:
        self.client.models.generate_content.return_value = SimpleNamespace(text="  ")

        with self.assertRaises(GeminiServiceError):
            generate_answer(
                "Question?",
                [RetrievedChunk("Document text", {"filename": "report.pdf"})],
            )


if __name__ == "__main__":
    unittest.main()
