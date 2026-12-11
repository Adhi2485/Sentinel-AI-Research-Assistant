"""Exercise real PDF extraction and indexing through HTTP, with offline model fakes."""

from pathlib import Path
import tempfile
import unittest

import fitz
from fastapi.testclient import TestClient

from api.main import create_app
from src.retrieval import RAGPipeline


class Embeddings:
    def encode(self, texts):
        return [[1.0] + [0.0] * 383 for _ in texts]


class Reranker:
    def predict(self, pairs):
        return [1.0] * len(pairs)


class Answers:
    def generate_answer_with_context(self, query, chunks):
        return chunks[0]["chunk"]["text"], chunks[:1]


class Summaries:
    def summarize(self, text):
        return text


class Conflicts:
    def analyze_chunks(self, chunks):
        return []


class PDFHTTPIntegrationTests(unittest.TestCase):
    def test_upload_query_summary_clear_and_malformed_retry(self):
        pipeline = RAGPipeline(embedding_model=Embeddings(), reranker=Reranker(),
                               qa_model=Answers(), summarizer=Summaries(), contradiction_detector=Conflicts())
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(pipeline_factory=lambda: pipeline, upload_dir=directory, allowed_hosts=["testserver"])
            with TestClient(app) as client:
                malformed = client.post("/upload_pdf", files={"file": ("broken.pdf", b"%PDF-1.7 not valid", "application/pdf")})
                self.assertEqual(malformed.status_code, 422)
                self.assertEqual(pipeline.documents_processed, set())
                with fitz.open() as document:
                    page = document.new_page()
                    page.insert_text((72, 72), "The Sentinel experiment used twelve samples.")
                    pdf = document.tobytes()
                upload = client.post("/upload_pdf", files={"file": ("study.pdf", pdf, "application/pdf")})
                self.assertEqual(upload.status_code, 200, upload.text)
                self.assertEqual(upload.json()["result"]["chunks_processed"], 1)
                response = client.post("/query", json={"query": "How many samples?"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("twelve", response.json()["answer"])
                self.assertEqual(response.json()["citations"], ["[study.pdf, Page 1]"])
                self.assertEqual(len(response.json()["retrieved_chunks"]), 1)
                self.assertIn("twelve", client.get("/summary", params={"filename": "study.pdf"}).json()["summary"])
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.assertEqual(client.delete("/clear_memory").status_code, 200)
                empty = client.post("/query", json={"query": "How many samples?"})
                self.assertEqual(empty.status_code, 200)
                self.assertEqual(empty.json()["retrieved_chunks"], [])


if __name__ == "__main__":
    unittest.main()
