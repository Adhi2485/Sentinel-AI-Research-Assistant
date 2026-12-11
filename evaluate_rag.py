"""Evaluate a declared PDF corpus against a user-supplied JSON question set."""

import argparse
import json
from pathlib import Path


def load_evaluation_inputs(pdf_dir: Path, dataset_path: Path) -> tuple[list[Path], list[dict]]:
    """Validate inputs before importing or initializing any ML models."""
    if not pdf_dir.is_dir():
        raise ValueError(f"PDF directory does not exist: {pdf_dir}")
    pdfs = sorted(
        (path for path in pdf_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.casefold(),
    )
    if not pdfs:
        raise ValueError("The evaluation corpus is empty; provide a directory containing PDFs")
    with dataset_path.open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON list")
    for item in dataset:
        if not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("query", "expected_answer")
        ):
            raise ValueError("Every dataset item must have non-empty query and expected_answer strings")
    return pdfs, dataset


def evaluate_system(pdf_dir: Path, dataset_path: Path, output: Path | None = None) -> dict:
    pdfs, dataset = load_evaluation_inputs(pdf_dir, dataset_path)
    from rouge_score import rouge_scorer
    import numpy as np
    from src.retrieval import RAGPipeline

    pipeline = RAGPipeline()
    for pdf in pdfs:
        print(f"Indexing {pdf.name}...")
        pipeline.process_document(str(pdf), pdf.name)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    results = []
    for item in dataset:
        response = pipeline.query(item["query"])
        generated = response["answer"]
        scores = scorer.score(item["expected_answer"], generated)
        # Reuse the loaded embedding model instead of allocating a second copy.
        expected_vector, generated_vector = np.asarray(
            pipeline.embedding_model.encode([item["expected_answer"], generated])
        )
        denominator = np.linalg.norm(expected_vector) * np.linalg.norm(generated_vector)
        similarity = float(np.dot(expected_vector, generated_vector) / denominator) if denominator else 0.0
        results.append({
            "query": item["query"],
            "expected_answer": item["expected_answer"],
            "generated_answer": generated,
            "citations": response["citations"],
            "rouge1": scores["rouge1"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
            "semantic_similarity": similarity,
        })
    report = {
        "documents": [pdf.name for pdf in pdfs],
        "question_count": len(results),
        "averages": {
            key: sum(result[key] for result in results) / len(results)
            for key in ("rouge1", "rougeL", "semantic_similarity")
        },
        "results": results,
        "limitations": "Text overlap and embedding similarity do not establish factual accuracy or citation correctness.",
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True, help="Directory containing evaluation PDFs")
    parser.add_argument("--dataset", type=Path, required=True, help="JSON list of query/expected_answer objects")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        evaluate_system(args.pdf_dir, args.dataset, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
