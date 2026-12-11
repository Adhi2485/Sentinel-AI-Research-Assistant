"""Regression tests use tiny local PDFs and fake models; no network/model downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz

from evaluate_rag import load_evaluation_inputs
from src.chunking import chunk_text
from src.contradiction import ContradictionDetector
from src.ingestion import clean_text, extract_text_from_pdf
from src.qa import QAModel
from src.retrieval import RAGPipeline
from src.vector_store import VectorStore


def chunk(text="research evidence", name="paper.pdf", page=1):
    return {"text": text, "document_name": name, "page_number": page}


class ChunkingTests(unittest.TestCase):
    def test_exact_size_has_no_redundant_tail(self):
        result = chunk_text([chunk(" ".join(map(str, range(250))))])
        self.assertEqual([len(item["text"].split()) for item in result], [250])

    def test_overlap_preserves_full_coverage(self):
        result = chunk_text([chunk(" ".join(map(str, range(460))))])
        self.assertEqual([len(item["text"].split()) for item in result], [250, 250])
        self.assertEqual(result[0]["text"].split()[-40:], result[1]["text"].split()[:40])
        self.assertEqual(result[-1]["text"].split()[-1], "459")

    def test_invalid_parameters_fail_instead_of_looping(self):
        for size, overlap in [(0, 0), (-1, 0), (10, 10), (10, 11), (10, -1)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                chunk_text([chunk()], chunk_size=size, overlap=overlap)


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture.pdf"

    def write_pdf(self, text="Research evidence", count=1, encrypted=False):
        with fitz.open() as document:
            for _ in range(count):
                page = document.new_page()
                if text:
                    page.insert_text((72, 72), text)
            kwargs = {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": "owner", "user_pw": "reader"} if encrypted else {}
            document.save(self.path, **kwargs)

    def test_metadata_and_handle_closed(self):
        self.write_pdf()
        self.assertEqual(extract_text_from_pdf(str(self.path), "named.pdf"), [chunk("Research evidence", "named.pdf")])
        # Windows refuses removal when the document handle remains open.
        self.path.unlink()

    def test_page_and_character_limits(self):
        self.write_pdf(count=2)
        with self.assertRaisesRegex(ValueError, "pages"):
            extract_text_from_pdf(str(self.path), "fixture.pdf", max_pages=1)
        with self.assertRaisesRegex(ValueError, "character"):
            extract_text_from_pdf(str(self.path), "fixture.pdf", max_chars=3)
        self.path.unlink()

    def test_blank_encrypted_and_invalid_files_rejected(self):
        self.write_pdf(text="")
        with self.assertRaisesRegex(ValueError, "OCR"):
            extract_text_from_pdf(str(self.path), "blank.pdf")
        self.path.unlink()
        self.write_pdf(encrypted=True)
        with self.assertRaisesRegex(ValueError, "Password"):
            extract_text_from_pdf(str(self.path), "encrypted.pdf")
        self.path.unlink()
        self.path.write_bytes(b"not a PDF")
        with self.assertRaises(ValueError):
            extract_text_from_pdf(str(self.path), "invalid.pdf")

    def test_cleaning_retains_numeric_content(self):
        self.assertEqual(clean_text("Accuracy\n95\npercent"), "Accuracy 95 percent")


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore(2)
        self.store.add_vectors([[1, 0]], [chunk("first evidence")])

    def test_invalid_batch_does_not_change_indexes(self):
        cases = [
            ([[0, 1], [1, 1]], [chunk()]),
            ([[0, 1, 2]], [chunk()]),
            ([[float("nan"), 1]], [chunk()]),
            ([[0, 1]], [chunk("...")]),
        ]
        for vectors, metadata in cases:
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                self.store.add_vectors(vectors, metadata)
            self.assertEqual(self.store.index.ntotal, 1)
            self.assertEqual(len(self.store.metadata), 1)
            self.assertEqual(len(self.store.tokenized_corpus), 1)

    def test_failure_building_index_does_not_commit(self):
        original_bm25 = self.store.bm25
        with patch("src.vector_store.faiss.clone_index") as clone:
            clone.return_value.add.side_effect = RuntimeError("allocation failed")
            with self.assertRaises(RuntimeError):
                self.store.add_vectors([[0, 1]], [chunk("second evidence")])
        self.assertEqual(self.store.index.ntotal, 1)
        self.assertIs(self.store.bm25, original_bm25)
        self.assertEqual(len(self.store.metadata), 1)

    def test_bm25_failure_does_not_commit(self):
        with patch("src.vector_store.BM25Okapi", side_effect=RuntimeError("BM25 failure")):
            with self.assertRaises(RuntimeError):
                self.store.add_vectors([[0, 1]], [chunk("second evidence")])
        self.assertEqual(self.store.index.ntotal, 1)
        self.assertEqual(len(self.store.metadata), 1)
        self.assertEqual(len(self.store.tokenized_corpus), 1)

    def test_search_is_bounded_stable_and_punctuation_aware(self):
        self.store.add_vectors([[0, 1], [1, 1]], [chunk("rareword conclusion", "second.pdf"), chunk("other topic", "third.pdf")])
        first = self.store.search([0, 1], "RAREWORD?", top_k=2)
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0]["chunk"]["document_name"], "second.pdf")
        self.assertEqual(first, self.store.search([0, 1], "RAREWORD?", top_k=2))
        self.store.reset()
        self.assertEqual(self.store.search([1, 0], "anything"), [])


class CharacterTokenizer:
    """A deterministic token budget stress test: one character per token."""
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens)

    def __call__(self, text, **kwargs):
        return TokenInputs(input_ids=self.encode(text)[:kwargs["max_length"]])


class TokenInputs(dict):
    def to(self, device):
        return self


class QATests(unittest.TestCase):
    def setUp(self):
        self.model = QAModel.__new__(QAModel)
        self.model.tokenizer = CharacterTokenizer()
        self.model.max_input_tokens = 512

    def test_invalid_limits_fail_before_loading_models(self):
        for limit in (0, -1, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                QAModel(max_input_tokens=limit)

    def test_braces_are_literal_and_context_provenance_is_bounded(self):
        first = {"chunk": chunk("a" * 800, "first.pdf"), "rerank_score": 1}
        second = {"chunk": chunk("second source", "second.pdf"), "rerank_score": 0}
        prompt, used = self.model.prepare_context("What is {x}?", [first, second])
        self.assertIn("What is {x}?", prompt)
        self.assertLessEqual(len(self.model.tokenizer.encode(prompt)), 512)
        self.assertEqual(len(used), 1)
        self.assertLess(len(used[0]["chunk"]["text"]), 800)
        self.assertEqual(first["chunk"]["text"], "a" * 800)

    def test_all_context_fits_and_long_questions_fail(self):
        _, used = self.model.prepare_context("Why?", [{"chunk": chunk("one")}, {"chunk": chunk("two", "second.pdf")}])
        self.assertEqual(len(used), 2)
        with self.assertRaisesRegex(ValueError, "shorten"):
            self.model.prepare_context("x" * 600, [{"chunk": chunk()}])

    def test_unverified_draft_is_replaced_and_its_citations_are_dropped(self):
        self.model.device = "cpu"
        self.model.model = Mock()
        context = [{"chunk": chunk("The timeout is 120 seconds.")}]
        for verdict in ("No", "maybe", "Yes."):
            with self.subTest(verdict=verdict):
                self.model.model.generate.side_effect = [[list(map(ord, "120 retries"))], [list(map(ord, verdict))]]
                answer, citations = self.model.generate_answer_with_context("How many retries?", context)
                self.assertEqual(bool(citations), verdict == "Yes.")
                self.assertEqual(answer == "120 retries", verdict == "Yes.")


class ContradictionTests(unittest.TestCase):
    def test_label_mapping_and_structured_bounded_pair(self):
        detector = ContradictionDetector.__new__(ContradictionDetector)
        detector.classifier = Mock(return_value=[{"label": "LABEL_0", "score": 0.9}])
        self.assertEqual(detector.detect("one", "two"), {"label": "contradiction", "score": 0.9})
        detector.classifier.assert_called_once_with(
            {"text": "one", "text_pair": "two"}, truncation="longest_first", max_length=512
        )

    def test_single_structured_pair_accepts_current_transformers_dict(self):
        detector = ContradictionDetector.__new__(ContradictionDetector)
        detector.classifier = Mock(return_value={"label": "contradiction", "score": 0.99})
        self.assertEqual(detector.detect("one", "two"), {"label": "contradiction", "score": 0.99})

    def test_same_document_is_skipped_and_failures_are_visible(self):
        detector = ContradictionDetector.__new__(ContradictionDetector)
        detector.classifier = Mock(side_effect=RuntimeError("model error"))
        self.assertEqual(detector.analyze_chunks([{"chunk": chunk("one")}, {"chunk": chunk("two")}]), [])
        with self.assertRaises(RuntimeError):
            detector.analyze_chunks([{"chunk": chunk("one")}, {"chunk": chunk("two", "other.pdf")}])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.embedding = Mock()
        self.embedding.encode.side_effect = lambda texts: [[1, 0] for _ in texts]
        self.summary = Mock()
        self.summary.summarize.return_value = "cached summary"
        self.qa = Mock()
        self.qa.generate_answer_with_context.side_effect = lambda query, results: ("answer", results[:1])
        self.reranker = Mock()
        self.reranker.predict.side_effect = lambda pairs: list(range(len(pairs), 0, -1))
        self.detector = Mock()
        self.detector.analyze_chunks.return_value = []
        self.pipeline = RAGPipeline(
            embedding_model=self.embedding, vector_store=VectorStore(2),
            reranker=self.reranker, qa_model=self.qa, summarizer=self.summary,
            contradiction_detector=self.detector,
        )

    def test_failed_summary_leaves_no_partial_document(self):
        self.summary.summarize.side_effect = RuntimeError("summary failure")
        with patch("src.retrieval.extract_text_from_pdf", return_value=[chunk()]):
            with self.assertRaises(RuntimeError):
                self.pipeline.process_document("unused.pdf", "paper.pdf")
        self.assertEqual(self.pipeline.vector_store.index.ntotal, 0)
        self.assertEqual(self.pipeline.documents_processed, set())
        self.assertIsNone(self.pipeline.get_summary("paper.pdf"))

    def test_duplicates_return_cached_summary_and_clear_resets_it(self):
        with patch("src.retrieval.extract_text_from_pdf", return_value=[chunk()]) as extract:
            result = self.pipeline.process_document("unused.pdf", "paper.pdf")
            duplicate = self.pipeline.process_document("different-content.pdf", "paper.pdf")
        self.assertEqual(result["status"], "success")
        self.assertEqual(duplicate["status"], "already processed")
        self.assertEqual(duplicate["summary"], "cached summary")
        self.assertIn("rename", duplicate["message"])
        extract.assert_called_once()
        self.pipeline.clear_memory()
        self.assertIsNone(self.pipeline.get_summary("paper.pdf"))
        self.assertEqual(self.pipeline.vector_store.index.ntotal, 0)

    def test_empty_response_contract_does_not_run_models(self):
        result = self.pipeline.query("Question?")
        self.assertEqual(set(result), {"answer", "citations", "retrieved_chunks", "contradictions", "status"})
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["retrieved_chunks"], [])
        self.embedding.encode.assert_not_called()

    def test_citations_include_only_context_sent_to_model(self):
        self.pipeline.vector_store.add_vectors(
            [[1, 0], [0, 1]], [chunk("first evidence", "one.pdf"), chunk("second evidence", "two.pdf")]
        )
        result = self.pipeline.query("evidence", top_k=2)
        self.assertEqual(result["citations"], [result["retrieved_chunks"][0]["source"]])
        self.assertEqual(len(result["retrieved_chunks"]), 2)
        self.assertEqual(result["answer"], "answer")

    def test_possible_conflict_has_distinct_status_and_both_passages(self):
        self.pipeline.vector_store.add_vectors(
            [[1, 0], [0, 1]], [chunk("Twelve samples", "one.pdf"), chunk("Eighteen samples", "two.pdf")]
        )
        self.qa.generate_answer_with_context.side_effect = lambda query, results: ("Eighteen.", results[:1])
        conflict = {
            "source_1": "[one.pdf, Page 1]", "text_1": "Twelve samples",
            "source_2": "[two.pdf, Page 1]", "text_2": "Eighteen samples", "score": 0.95,
        }
        self.detector.analyze_chunks.return_value = [conflict]

        result = self.pipeline.query("How many samples?", top_k=2)

        self.assertEqual(result["status"], "possible_conflict")
        self.assertEqual(result["answer"], "Eighteen.")
        self.assertEqual(result["contradictions"], [conflict])
        self.assertEqual(len(result["citations"]), 1)

    def test_insufficient_evidence_does_not_cite_retrieved_but_unused_pages(self):
        self.pipeline.vector_store.add_vectors([[1, 0]], [chunk("Unrelated passage")])
        self.qa.generate_answer_with_context.side_effect = lambda query, results: ("Unverified claim", [])
        result = self.pipeline.query("What is the answer?")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertNotIn("Unverified claim", result["answer"])
        self.assertFalse(result["citations"])
        self.assertEqual(len(result["retrieved_chunks"]), 1)

    def test_query_limits_apply_without_model_work(self):
        for query, top_k in [(" ", 5), ("q", 0), ("q", 11)]:
            with self.subTest(query=query, top_k=top_k), self.assertRaises(ValueError):
                self.pipeline.query(query, top_k)
        self.embedding.encode.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_empty_corpus_and_bad_dataset_are_rejected_before_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "questions.json"
            dataset.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus is empty"):
                load_evaluation_inputs(root, dataset)
            (root / "paper.PDF").write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "non-empty JSON list"):
                load_evaluation_inputs(root, dataset)
            dataset.write_text(json.dumps([{"query": "q", "expected_answer": ""}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected_answer"):
                load_evaluation_inputs(root, dataset)
            dataset.write_text(json.dumps([{"query": "q", "expected_answer": "answer"}]), encoding="utf-8")
            pdfs, questions = load_evaluation_inputs(root, dataset)
            self.assertEqual([pdf.name for pdf in pdfs], ["paper.PDF"])
            self.assertEqual(len(questions), 1)


if __name__ == "__main__":
    unittest.main()
