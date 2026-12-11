"""Natural-language inference over bounded, correctly tokenized text pairs."""


class ContradictionDetector:
    def __init__(self, model_name: str = "cross-encoder/nli-distilroberta-base"):
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline("text-classification", model=model_name, device=device)

    def detect(self, premise: str, hypothesis: str) -> dict:
        result = self.classifier(
            {"text": premise, "text_pair": hypothesis},
            truncation="longest_first",
            max_length=512,
        )
        # Transformers returns a dict for a single structured pair. Older
        # pipeline versions may wrap that classification in a list.
        if isinstance(result, list):
            result = result[0]
        label_map = {
            "label_0": "contradiction",
            "label_1": "entailment",
            "label_2": "neutral",
        }
        label = result["label"].lower()
        return {"label": label_map.get(label, label), "score": float(result["score"])}

    def analyze_chunks(self, chunks: list[dict]) -> list[dict]:
        contradictions = []
        for i, first in enumerate(chunks):
            chunk1 = first["chunk"]
            for second in chunks[i + 1:]:
                chunk2 = second["chunk"]
                # This feature describes disagreement between documents.
                if chunk1["document_name"] == chunk2["document_name"]:
                    continue
                result = self.detect(chunk1["text"], chunk2["text"])
                if result["label"] == "contradiction" and result["score"] > 0.6:
                    contradictions.append({
                        "source_1": f"[{chunk1['document_name']}, Page {chunk1['page_number']}]",
                        "text_1": chunk1["text"],
                        "source_2": f"[{chunk2['document_name']}, Page {chunk2['page_number']}]",
                        "text_2": chunk2["text"],
                        "score": result["score"],
                    })
        return contradictions
