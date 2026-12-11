import unittest

from scripts.benchmark_retrieval import score
from src.vector_store import VectorStore


class BenchmarkRegressionTests(unittest.TestCase):
    def test_search_modes_use_distinct_retrievers(self):
        store = VectorStore(2)
        store.add_vectors([[0, 0], [1, 1]], [{"text": "nearest vector"}, {"text": "keyword match"}])
        self.assertEqual(store.search(None, "keyword", 1, mode="keyword")[0]["chunk"]["text"], "keyword match")
        self.assertEqual(store.search([0, 0], "keyword", 1, mode="semantic")[0]["chunk"]["text"], "nearest vector")
        self.assertEqual(len(store.search([0, 0], "keyword", 2, mode="hybrid")), 2)
        self.assertEqual(store.search(None, "unmatched", 1, mode="keyword"), [])

    def test_gold_conflict_requires_one_pair_with_both_sides(self):
        case = {"type": "conflict", "evidence": [["old"], ["new"]]}
        response = {
            "answer": "Provisional answer.\n\nAn answer", "citations": ["old", "unrelated"],
            "retrieved_chunks": [{"source": "old"}, {"source": "new"}],
            "contradictions": [{"source_1": "old", "source_2": "unrelated"}],
        }
        result = score(case, response)
        self.assertEqual(result["citation_coverage"], 0.5)
        self.assertEqual(result["retrieval_coverage"], 1)
        self.assertFalse(result["gold_conflict_flagged"])
        response["contradictions"].append({"source_1": "new", "source_2": "old"})
        self.assertTrue(score(case, response)["gold_conflict_flagged"])

    def test_abstention_ignores_provisional_warning(self):
        case = {"type": "unanswerable", "evidence": []}
        response = {"answer": "Provisional answer. Not enough information.\n\nTwenty.",
                    "citations": [], "retrieved_chunks": [], "contradictions": []}
        self.assertFalse(score(case, response)["abstention_phrase"])
        response["answer"] = "There is not enough information."
        self.assertTrue(score(case, response)["abstention_phrase"])
        response.update(answer="The supplied evidence does not resolve this question.", status="insufficient_evidence")
        self.assertTrue(score(case, response)["abstention_phrase"])
