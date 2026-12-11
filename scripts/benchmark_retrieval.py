"""Compare Sentinel retrieval methods using a checked public PDF corpus."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODES = ("keyword", "semantic", "hybrid")


def score(case, response):
    groups = [set(group) for group in case["evidence"]]
    gold = set().union(*groups)
    cited = set(response["citations"])
    retrieved = {chunk["source"] for chunk in response["retrieved_chunks"]}
    # The application prepends a two-paragraph warning on a potential conflict.
    answer = response["answer"]
    if answer.startswith("Provisional answer."):
        answer = answer.partition("\n\n")[2]
    abstained = response.get("status") == "insufficient_evidence" or bool(re.search(
        r"\b(?:not enough information|insufficient information|not (?:stated|specified|provided|mentioned|given)|"
        r"do(?:es)? not (?:specify|provide|state|mention|give)|no relevant documents)\b",
        answer.lower().replace("’", "'")
    ))
    pairs = [{item["source_1"], item["source_2"]} for item in response["contradictions"]]
    return {
        "citation_hits": len(cited & gold), "citation_count": len(cited),
        "citation_coverage": mean(bool(group & cited) for group in groups) if groups else None,
        "retrieval_coverage": mean(bool(group & retrieved) for group in groups) if groups else None,
        "gold_conflict_flagged": any(all(group & pair for group in groups) for pair in pairs)
        if case["type"] == "conflict" else None,
        "any_conflict_flagged": bool(pairs),
        "abstention_phrase": abstained,
    }


def summarize(rows):
    supported = [row for row in rows if row["citation_coverage"] is not None]
    conflicts = [row for row in rows if row["type"] == "conflict"]
    unanswerable = [row for row in rows if row["type"] == "unanswerable"]
    citation_count = sum(row["citation_count"] for row in supported)
    return {
        "retrieval_coverage_at_5": mean(row["retrieval_coverage"] for row in supported),
        "citation_precision": sum(row["citation_hits"] for row in supported) / citation_count if citation_count else None,
        "citation_coverage": mean(row["citation_coverage"] for row in supported),
        "gold_conflict_pairs_detected": sum(row["gold_conflict_flagged"] for row in conflicts),
        "full_conflict_evidence_retrieved": sum(row["retrieval_coverage"] == 1 for row in conflicts),
        "no_answer_with_abstention_phrase": sum(row["abstention_phrase"] for row in unanswerable),
        "no_answer_with_citations": sum(bool(row["citation_count"]) for row in unanswerable),
        "median_query_seconds": round(median(row["seconds"] for row in rows), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((ROOT / "benchmarks/http-rfc-v1.json").read_text(encoding="utf-8"))
    for name, source in spec["corpus"].items():
        if sha256((args.pdf_dir / name).read_bytes()).hexdigest() != source["sha256"]:
            parser.error(f"Corpus checksum mismatch: {name}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import torch
    from src.chunking import chunk_text
    from src.ingestion import extract_text_from_pdf
    from src.retrieval import RAGPipeline

    # Summarization is never used by query, and is excluded from benchmark setup.
    pipeline = RAGPipeline(summarizer=object())
    chunks = []
    for name in spec["corpus"]:
        chunks.extend(chunk_text(extract_text_from_pdf(args.pdf_dir / name, name)))
    pipeline.vector_store.add_vectors(pipeline.embedding_model.encode([chunk["text"] for chunk in chunks]), chunks)
    results = {mode: [] for mode in MODES}
    for i, case in enumerate(spec["cases"]):
        # Rotate order so the same method is not always first on a question.
        for mode in MODES[i % len(MODES):] + MODES[:i % len(MODES)]:
            start = perf_counter()
            response = pipeline.query(case["query"], top_k=5, mode=mode)
            elapsed = perf_counter() - start
            results[mode].append({**case, **response, **score(case, response), "seconds": round(elapsed, 3)})
            print(f"{case['id']} / {mode}: {elapsed:.2f}s", flush=True)
    report = {
        "corpus": spec["corpus"], "chunks": len(chunks), "top_k": 5,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "versions": {name: version(name) for name in ("torch", "transformers", "sentence-transformers", "PyMuPDF")},
        "metrics": {mode: summarize(rows) for mode, rows in results.items()},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
