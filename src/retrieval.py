"""Local RAG orchestration. Callers must serialize access to this shared pipeline."""

from .ingestion import extract_text_from_pdf
from .chunking import chunk_text
from .vector_store import VectorStore
from .qa import INSUFFICIENT_EVIDENCE


class RAGPipeline:
    def __init__(
        self, *, embedding_model=None, vector_store=None, reranker=None,
        qa_model=None, summarizer=None, contradiction_detector=None,
    ):
        # Imports stay inside initialization so API/tests can inject offline fakes.
        if embedding_model is None:
            from .embeddings import EmbeddingModel
            embedding_model = EmbeddingModel()
        if reranker is None:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        if qa_model is None:
            from .qa import QAModel
            qa_model = QAModel()
        if summarizer is None:
            from .summarizer import Summarizer
            summarizer = Summarizer()
        if contradiction_detector is None:
            from .contradiction import ContradictionDetector
            contradiction_detector = ContradictionDetector()
        self.embedding_model = embedding_model
        self.vector_store = vector_store if vector_store is not None else VectorStore()
        self.reranker = reranker
        self.qa_model = qa_model
        self.summarizer = summarizer
        self.contradiction_detector = contradiction_detector
        self.documents_processed = set()
        self.document_summaries = {}
        self.document_chunk_counts = {}

    def clear_memory(self):
        self.vector_store.reset()
        self.documents_processed.clear()
        self.document_summaries.clear()
        self.document_chunk_counts.clear()

    def get_summary(self, filename: str) -> str | None:
        return self.document_summaries.get(filename)

    def process_document(self, pdf_path: str, filename: str) -> dict:
        if filename in self.documents_processed:
            return {
                "status": "already processed",
                "message": "A document with this name is already indexed; rename the file to index different content.",
                "summary": self.document_summaries[filename],
                "chunks_processed": self.document_chunk_counts[filename],
            }
        pages_data = extract_text_from_pdf(pdf_path, filename)
        chunks = chunk_text(pages_data)
        if not chunks:
            raise ValueError("No searchable text could be extracted")
        embeddings = self.embedding_model.encode([chunk["text"] for chunk in chunks])
        # Complete all fallible model work before publishing any document state.
        summary = self.summarizer.summarize(" ".join(page["text"] for page in pages_data))
        self.vector_store.add_vectors(embeddings, chunks)
        self.document_summaries[filename] = summary
        self.document_chunk_counts[filename] = len(chunks)
        self.documents_processed.add(filename)
        return {"status": "success", "chunks_processed": len(chunks), "summary": summary}

    def query(self, user_query: str, top_k: int = 5, *, mode: str = "hybrid") -> dict:
        user_query = user_query.strip()
        if not user_query:
            raise ValueError("Query cannot be empty")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")
        if mode not in {"keyword", "semantic", "hybrid"}:
            raise ValueError("Unknown retrieval mode")
        empty = {
            "answer": "No relevant documents found. Please upload documents first.",
            "citations": [], "retrieved_chunks": [], "contradictions": [],
            "status": "insufficient_evidence",
        }
        if self.vector_store.index.ntotal == 0:
            return empty
        query_vector = None if mode == "keyword" else self.embedding_model.encode([user_query])[0]
        candidates = self.vector_store.search(query_vector, query_text=user_query, top_k=top_k * 2, mode=mode)
        if not candidates:
            return {**empty, "answer": INSUFFICIENT_EVIDENCE}
        scores = self.reranker.predict([[user_query, result["chunk"]["text"]] for result in candidates])
        for result, score in zip(candidates, scores, strict=True):
            result["rerank_score"] = float(score)
        final_results = sorted(candidates, key=lambda result: result["rerank_score"], reverse=True)[:top_k]
        answer, included = self.qa_model.generate_answer_with_context(user_query, final_results)
        citations = list(dict.fromkeys(
            f"[{result['chunk']['document_name']}, Page {result['chunk']['page_number']}]"
            for result in included
        ))
        # A passage-level flag may concern a different claim than the question.
        # Qualify the answer without treating the NLI signal as a verified finding.
        contradictions = self.contradiction_detector.analyze_chunks(final_results)
        if not included:
            answer = INSUFFICIENT_EVIDENCE
            status = "insufficient_evidence"
        elif contradictions:
            status = "possible_conflict"
        else:
            status = "answered"
        transparent_chunks = [
            {
                "text": result["chunk"]["text"],
                "score": result["rerank_score"],
                "source": f"[{result['chunk']['document_name']}, Page {result['chunk']['page_number']}]",
            }
            for result in final_results
        ]
        return {
            "answer": answer, "citations": citations, "status": status,
            "retrieved_chunks": transparent_chunks, "contradictions": contradictions,
        }
