# Public PDF benchmark

HTTP RFC v1 uses the full [RFC 2616 PDF](https://www.rfc-editor.org/rfc/rfc2616.pdf)
and [RFC 9110 PDF](https://www.rfc-editor.org/rfc/rfc9110.pdf). RFC 2616 is historical.
The expected evidence uses one-based physical PDF pages, which can differ from the
text edition. The manifest pins both SHA-256 hashes and records eight hand-labeled
questions. Download the PDFs from the publisher into a local folder.

```powershell
New-Item -ItemType Directory -Force integration-output/rfc | Out-Null
curl.exe -fLsS https://www.rfc-editor.org/rfc/rfc2616.pdf -o integration-output/rfc/rfc2616.pdf
curl.exe -fLsS https://www.rfc-editor.org/rfc/rfc9110.pdf -o integration-output/rfc/rfc9110.pdf
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py --pdf-dir integration-output/rfc --output integration-output/http-rfc-v1-results.json
```

The runner requires cached model weights and verifies the PDF hashes before loading
models. Each method retrieves up to ten candidates and shares the same cross-encoder
reranker, five-chunk cutoff, answer generator, prompt budget, and conflict detector.
Keyword uses BM25, semantic uses embedding distance, and hybrid combines their ranks.

- Evidence coverage measures how many required page groups appear in the top five
  passages or cited pages. Pages within one group are acceptable alternatives.
- Citation precision counts cited pages in the hand-labeled set on answerable cases.
  It measures page attribution. It does not validate each generated claim.
- Conflict detection counts flagged pairs that span both labeled sides of a change.
- Unanswerable cases use the explicit insufficient-evidence status, with a phrase
  heuristic for older responses. They also report whether the system emitted
  citations. Read the saved answer text to judge ambiguous cases.

The local JSON report includes per-case answers and timing. The first run and its
limitations are recorded in [DEVELOPMENT.md](../DEVELOPMENT.md).

The first run used these cached revisions. The application currently resolves
model names through the local cache, so check these revisions when reproducing
the recorded run.

| Model | Revision |
| --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | `c5ee24cb16019beea0893ab7796b1df96625c6b8` |
| `google/flan-t5-large` | `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` |
| `cross-encoder/nli-distilroberta-base` | `b14d131f9d32668a5e6a982729b57ff6ed5dfcbd` |
