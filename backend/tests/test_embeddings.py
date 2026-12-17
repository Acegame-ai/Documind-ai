import unittest
from unittest.mock import patch

import numpy as np

from app.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingGenerationError,
    _load_model,
    generate_embeddings,
)


class GenerateEmbeddingsTests(unittest.TestCase):
    def setUp(self) -> None:
        _load_model.cache_clear()
        self.model_constructor = patch("app.embeddings.SentenceTransformer")
        self.mock_sentence_transformer = self.model_constructor.start()
        self.addCleanup(self.model_constructor.stop)
        self.addCleanup(_load_model.cache_clear)

    def set_encoded_vectors(self, model, count: int, dimensions: int = 384) -> None:
        model.encode.return_value = np.ones((count, dimensions), dtype=np.float32)

    def test_encodes_a_text_and_returns_chromadb_compatible_float_lists(self) -> None:
        model = self.mock_sentence_transformer.return_value
        self.set_encoded_vectors(model, count=1)

        embeddings = generate_embeddings(["A question about the document."])

        self.mock_sentence_transformer.assert_called_once_with(DEFAULT_MODEL_NAME)
        model.encode.assert_called_once_with(
            ["A question about the document."],
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        self.assertEqual(len(embeddings), 1)
        self.assertEqual(len(embeddings[0]), 384)
        self.assertIsInstance(embeddings[0][0], float)

    def test_encodes_multiple_chunks_using_the_configured_batch_size(self) -> None:
        model = self.mock_sentence_transformer.return_value
        self.set_encoded_vectors(model, count=3, dimensions=4)
        texts = ["First chunk.", "Second chunk.", "Third chunk."]

        embeddings = generate_embeddings(texts, batch_size=2)

        model.encode.assert_called_once_with(
            texts,
            batch_size=2,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        self.assertEqual(len(embeddings), 3)
        self.assertTrue(all(len(vector) == 4 for vector in embeddings))

    def test_reuses_the_loaded_model_for_subsequent_calls(self) -> None:
        model = self.mock_sentence_transformer.return_value
        self.set_encoded_vectors(model, count=1)

        generate_embeddings(["First call."])
        generate_embeddings(["Second call."])

        self.mock_sentence_transformer.assert_called_once_with(DEFAULT_MODEL_NAME)
        self.assertEqual(model.encode.call_count, 2)

    def test_empty_input_returns_no_vectors_without_loading_the_model(self) -> None:
        self.assertEqual(generate_embeddings([]), [])

        self.mock_sentence_transformer.assert_not_called()

    def test_rejects_empty_or_invalid_text_values(self) -> None:
        with self.assertRaises(ValueError):
            generate_embeddings([""])
        with self.assertRaises(ValueError):
            generate_embeddings(["  "])
        with self.assertRaises(TypeError):
            generate_embeddings(["valid text", None])  # type: ignore[list-item]
        self.mock_sentence_transformer.assert_not_called()

    def test_validates_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            generate_embeddings(["valid text"], batch_size=0)
        with self.assertRaises(TypeError):
            generate_embeddings(["valid text"], batch_size=True)  # type: ignore[arg-type]
        self.mock_sentence_transformer.assert_not_called()

    def test_rejects_invalid_model_output(self) -> None:
        model = self.mock_sentence_transformer.return_value
        model.encode.return_value = np.array([1.0, 2.0], dtype=np.float32)

        with self.assertRaises(EmbeddingGenerationError):
            generate_embeddings(["A question."])


if __name__ == "__main__":
    unittest.main()
