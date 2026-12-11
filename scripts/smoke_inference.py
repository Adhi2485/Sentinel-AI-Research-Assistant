"""Opt-in HTTP smoke test with real, locally cached models and synthetic PDFs."""

import os
from pathlib import Path
import sys
import tempfile

import fitz
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import create_app


def make_pdf(count):
    # Long enough to invoke BART instead of its short-text shortcut.
    text = (
        f"The Sentinel experiment used {count} quartz samples. "
        "The research team measured the samples in the laboratory using the same procedure. "
        "Each specimen was numbered before testing. Measurements were recorded by two researchers "
        "and checked against the original laboratory notes. The study used quartz throughout. "
        "The report describes the preparation and the subsequent measurements."
    )
    with fitz.open() as document:
        page = document.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 530, 700), text)
        return document.tobytes()


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    with tempfile.TemporaryDirectory() as uploads:
        app = create_app(upload_dir=uploads, allowed_hosts=["testserver"])
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            for name, count in (("study.pdf", "twelve"), ("comparison.pdf", "eighteen")):
                response = client.post("/upload_pdf", files={"file": (name, make_pdf(count), "application/pdf")})
                response.raise_for_status()
                result = response.json()["result"]
                assert result["summary"].strip() and result["chunks_processed"] == 1, result
                print(f"Indexed and summarized {name}", flush=True)
            response = client.post("/query", json={"query": "How many quartz samples were used?"})
            response.raise_for_status()
            answer = response.json()
            assert any(count in answer["answer"].lower() for count in ("twelve", "eighteen", "12", "18")), answer
            assert answer["citations"] and len(answer["retrieved_chunks"]) == 2, answer
            assert answer["contradictions"], answer
            assert answer["status"] == "possible_conflict", answer
            assert {answer["contradictions"][0][key] for key in ("source_1", "source_2")} == {
                "[comparison.pdf, Page 1]", "[study.pdf, Page 1]"
            }, answer
            check = app.state.pipeline.contradiction_detector.detect(
                "All the doors are closed.", "All the doors are open."
            )
            assert check["label"] == "contradiction", check
            assert not list(Path(uploads).iterdir())
            print(f"Answer: {answer['answer']} | Sources: {answer['citations']}", flush=True)
            print(f"Real NLI: {check} | Query conflict flags: {len(answer['contradictions'])}", flush=True)


if __name__ == "__main__":
    main()
