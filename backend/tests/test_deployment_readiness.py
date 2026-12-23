import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"


class DeploymentReadinessTests(unittest.TestCase):
    def test_firebase_hosting_publishes_frontend_dist(self):
        config = json.loads(
            (PROJECT_ROOT / "firebase.json").read_text(encoding="utf-8")
        )

        self.assertEqual(config["hosting"]["public"], "frontend/dist")

    def test_render_starts_one_uvicorn_worker_on_render_port(self):
        render = (PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")

        self.assertIn("--host 0.0.0.0", render)
        self.assertIn("--port $PORT", render)
        self.assertIn("--workers 1", render)
        self.assertIn("healthCheckPath: /health/ready", render)

    def test_schema_and_application_embedding_dimensions_match(self):
        schema = (
            BACKEND_ROOT / "migrations" / "001_initial_schema.sql"
        ).read_text(encoding="utf-8")
        vector_store = (
            BACKEND_ROOT / "app" / "postgres_vector_store.py"
        ).read_text(encoding="utf-8")

        self.assertIn("embedding extensions.vector(384)", schema)
        self.assertIn("EMBEDDING_DIMENSION = 384", vector_store)

    def test_schema_has_owner_cascades_and_owner_indexes(self):
        schema = (
            BACKEND_ROOT / "migrations" / "001_initial_schema.sql"
        ).read_text(encoding="utf-8")

        self.assertIn("documents(owner_uid, id) ON DELETE CASCADE", schema)
        self.assertIn("conversations(owner_uid, id) ON DELETE CASCADE", schema)
        self.assertIn("document_chunks_owner_document_idx", schema)
        self.assertIn("documents_owner_filename_ci_idx", schema)
        self.assertIn("UNIQUE (owner_uid, document_id, chunk_index)", schema)

    def test_frontend_env_example_has_public_firebase_and_api_config(self):
        env_example = (
            PROJECT_ROOT / "frontend" / ".env.example"
        ).read_text(encoding="utf-8")

        self.assertIn("VITE_API_BASE_URL=", env_example)
        self.assertIn("VITE_FIREBASE_API_KEY=", env_example)
        self.assertIn("VITE_FIREBASE_PROJECT_ID=", env_example)


if __name__ == "__main__":
    unittest.main()
