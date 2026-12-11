"""API boundary regressions; no model imports, downloads, or user documents."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import create_app, validate_filename


class FakePipeline:
    def __init__(self):
        self.documents_processed = set()
        self.summaries = {}
        self.vector_store = SimpleNamespace(metadata=[], embedding_dim=384, index=SimpleNamespace(ntotal=0))
        self.paths = []
        self.queries = []
        self.failure = None
        self.started = Event()
        self.release = Event()
        self.block = False

    def process_document(self, path, filename):
        self.paths.append(Path(path))
        assert Path(path).read_bytes().startswith(b"%PDF-")
        if self.failure:
            raise self.failure
        if filename in self.documents_processed:
            return {"status": "already processed", "summary": self.summaries[filename]}
        self.documents_processed.add(filename)
        self.summaries[filename] = "Test summary"
        self.vector_store.metadata.append({"document_name": filename, "page_number": 1, "text": "Test evidence"})
        self.vector_store.index.ntotal += 1
        return {"status": "success", "summary": "Test summary", "chunks_processed": 1}

    def query(self, query):
        self.queries.append(query)
        if self.block:
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("test timed out")
        if self.failure:
            raise self.failure
        return {"answer": "No documents found.", "citations": [], "retrieved_chunks": [], "contradictions": []}

    def get_summary(self, filename):
        return self.summaries.get(filename)

    def clear_memory(self):
        self.documents_processed.clear()
        self.summaries.clear()
        self.vector_store.metadata.clear()
        self.vector_store.index.ntotal = 0


class APIRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.upload_dir = Path(self.temporary.name) / "uploads"
        self.pipeline = FakePipeline()
        self.app = create_app(pipeline_factory=lambda: self.pipeline, upload_dir=self.upload_dir,
                              max_upload_bytes=2048, allowed_hosts=["testserver", "localhost"],
                              allowed_origins=["http://localhost:5173"])
        self.client = self.enterContext(TestClient(self.app))

    def upload(self, filename="paper.PDF", content=b"%PDF-1.7\ntest"):
        return self.client.post("/upload_pdf", files={"file": (filename, content, "application/pdf")})

    def test_health_and_empty_query_contract(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "online", "busy": False})
        response = self.client.post("/query", json={"query": "  What does {x} mean?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["retrieved_chunks"], [])
        self.assertEqual(self.pipeline.queries, ["What does {x} mean?"])

    def test_invalid_queries_never_reach_model(self):
        for query in ("", " \n\t", "x" * 2001, 42, None):
            with self.subTest(query=repr(query)[:40]):
                self.assertEqual(self.client.post("/query", json={"query": query}).status_code, 422)
        self.assertEqual(self.pipeline.queries, [])

    def test_filename_validation_blocks_paths(self):
        for filename in (None, "", "../attack.pdf", "..\\attack.pdf", "C:attack.pdf", "a\x00.pdf", ".pdf", "a.txt", "a" * 256 + ".pdf"):
            with self.subTest(filename=filename), self.assertRaises(HTTPException):
                validate_filename(filename)
        self.assertEqual(self.upload("../attack.pdf").status_code, 400)
        self.assertEqual(self.pipeline.paths, [])

    def test_valid_upload_uses_unique_temporary_path_and_removes_it(self):
        response = self.upload()
        self.assertEqual(response.status_code, 200, response.text)
        path = self.pipeline.paths[0]
        self.assertEqual(path.parent, self.upload_dir)
        self.assertNotEqual(path.name, "paper.PDF")
        self.assertFalse(path.exists())
        self.assertEqual(list(self.upload_dir.iterdir()), [])
        self.assertEqual(response.json()["filename"], "paper.PDF")

    def test_duplicate_keeps_original_summary(self):
        self.upload()
        response = self.upload()
        self.assertEqual(response.json()["result"]["status"], "already processed")
        self.assertEqual(response.json()["result"]["summary"], "Test summary")
        self.assertEqual(self.pipeline.vector_store.index.ntotal, 1)

    def test_invalid_and_empty_files_rejected_without_model_call(self):
        for content in (b"", b"this is not a pdf"):
            self.assertEqual(self.upload(content=content).status_code, 400)
        self.assertEqual(self.pipeline.paths, [])

    def test_file_size_limit_before_pipeline(self):
        self.assertEqual(self.upload(content=b"%PDF-" + b"x" * 2048).status_code, 413)
        self.assertEqual(self.pipeline.paths, [])
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_request_body_limits_and_wrong_content_type(self):
        response = self.client.post("/upload_pdf", content=b"x" * 70000,
                                    headers={"Content-Type": "multipart/form-data; boundary=test"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.client.post("/query", content=b"x" * 17000).status_code, 413)
        self.assertEqual(self.client.post("/upload_pdf", data={"file": "not a file"}).status_code, 415)

    def test_chunked_request_cannot_bypass_limit(self):
        response = self.client.post("/query", content=iter([b"x" * 10000, b"x" * 10000]),
                                    headers={"Content-Type": "application/json"})
        self.assertNotIn("content-length", response.request.headers)
        self.assertEqual(response.status_code, 413)

    def test_declared_length_does_not_bypass_actual_limit(self):
        response = self.client.post("/query", content=b"x" * 17000,
                                    headers={"Content-Length": "1"})
        self.assertEqual(response.status_code, 413)
        for length in ("-1", "oops"):
            response = self.client.post("/query", content=b"{}", headers={"Content-Length": length})
            self.assertEqual(response.status_code, 400)

    def test_invalid_pdf_cleanup_and_lock_release(self):
        self.pipeline.failure = ValueError("The PDF is encrypted.")
        response = self.upload()
        self.assertEqual(response.status_code, 422)
        self.assertIn("encrypted", response.json()["detail"])
        self.assertEqual(list(self.upload_dir.iterdir()), [])
        self.pipeline.failure = None
        self.assertEqual(self.upload().status_code, 200)

    def test_unexpected_failure_is_sanitized_and_cleanup_runs(self):
        self.pipeline.failure = RuntimeError("private/path/secret")
        with self.assertLogs("api.main", level="ERROR"):
            response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret", response.text)
        self.assertEqual(list(self.upload_dir.iterdir()), [])
        self.assertFalse(self.app.state.operation_lock.locked())

    def test_summary_and_clear_lifecycle(self):
        self.assertEqual(self.client.get("/summary", params={"filename": "paper.PDF"}).status_code, 404)
        self.upload()
        self.assertEqual(self.client.get("/summary", params={"filename": "paper.PDF"}).json()["summary"], "Test summary")
        telemetry = self.client.get("/system_telemetry").json()
        self.assertEqual(telemetry["document_names"], ["paper.PDF"])
        self.assertEqual(telemetry["faiss_index_size"], 1)
        self.assertEqual(self.client.delete("/clear_memory").status_code, 200)
        self.assertEqual(self.client.get("/summary", params={"filename": "paper.PDF"}).status_code, 404)
        self.assertEqual(self.client.get("/system_telemetry").json()["memory_sample"], None)

    def test_health_remains_responsive_and_mutations_reject_overlap(self):
        self.pipeline.block = True
        with ThreadPoolExecutor(max_workers=2) as pool:
            query = pool.submit(self.client.post, "/query", json={"query": "test"})
            try:
                self.assertTrue(self.pipeline.started.wait(2))
                health = pool.submit(self.client.get, "/health").result(timeout=2)
                self.assertEqual(health.json(), {"status": "online", "busy": True})
                self.assertEqual(self.client.delete("/clear_memory").status_code, 409)
                self.assertEqual(self.upload().status_code, 409)
                self.assertEqual(self.client.post("/query", json={"query": "other"}).status_code, 409)
            finally:
                self.pipeline.release.set()
            self.assertEqual(query.result(timeout=2).status_code, 200)
        self.assertFalse(self.app.state.operation_lock.locked())

    def test_origin_and_host_restrictions(self):
        self.assertEqual(self.client.delete("/clear_memory", headers={"Origin": "https://evil.example"}).status_code, 403)
        response = self.client.post("/query", json={"query": "test"}, headers={"Origin": "http://localhost:5173"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
        self.assertNotIn("access-control-allow-credentials", response.headers)
        self.assertEqual(self.client.get("/health", headers={"Host": "evil.example"}).status_code, 400)

    def test_offline_state_returns_503(self):
        self.app.state.pipeline = None
        self.assertEqual(self.client.get("/health").status_code, 503)
        self.assertEqual(self.client.post("/query", json={"query": "test"}).status_code, 503)

    def test_wildcard_configuration_rejected(self):
        with self.assertRaises(ValueError):
            create_app(allowed_origins=["*"])
        with self.assertRaises(ValueError):
            create_app(allowed_hosts=["*"])


if __name__ == "__main__":
    unittest.main()
