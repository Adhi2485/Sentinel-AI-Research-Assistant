# Sentinel AI Research Assistant

Sentinel is a local PDF research workspace. Ask a question across documents,
inspect cited page excerpts beside the answer, and compare passages when the
models flag a possible disagreement.

![Sentinel showing a source comparison and page excerpts from the HTTP RFC demo](docs/sentinel-demo.png)

## Two-minute demo

1. Start Sentinel and upload the public [RFC 2616](https://www.rfc-editor.org/rfc/rfc2616.pdf)
   and [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.pdf) PDFs. Wait for both to
   finish indexing. The first model startup and upload can take longer on CPU.
2. Use **Find a fact** to ask which header a 411 response requires. Open a source
   in the Sources panel and check the passage against the answer.
3. Ask how the two RFCs differ on a **301 redirect after POST**. Compare the two
   excerpts when Sentinel flags a possible disagreement. RFC 2616 is historical.
4. Ask for **Jupiter's orbital period**. The HTTP PDFs cannot answer it. Look for
   **Insufficient evidence** and an empty list of citations.

## Project highlights

- FastAPI and React workspace with page citations, source inspection, and side-by-side evidence.
- BM25 keyword search, FAISS semantic search, reciprocal rank fusion, and cross-encoder reranking.
- A second model pass checks whether the retrieved context supports the draft answer. The check can miss unsupported claims, so cited pages remain available for review.
- A [reproducible public PDF benchmark](benchmarks/README.md) compares all three search methods with the same downstream models. [Full results and failure cases](DEVELOPMENT.md#public-pdf-benchmark-results--http-rfc-v1).

On this small benchmark, hybrid search with the evidence check declined all
three unanswerable questions without adding citations, up from one correct
decline before the change. It also answered fewer direct facts, so the demo
shows where review matters. [Before and after results](DEVELOPMENT.md#one-day-demo-pass).

**Résumé bullet:** Built a local PDF research assistant with React, FastAPI, FAISS,
and BM25, with page citations, evidence comparison, and a reproducible benchmark
for keyword, semantic, and hybrid retrieval.

## Run locally

Use Python 3.14 and Node.js 24. The pinned Python dependency set was resolved on
Windows with CPython 3.14. Other platforms and GPU-specific installs may need a
separately verified dependency set. The first start needs access to Hugging Face
to download five model checkpoints. Startup and inference can take time on CPU.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [the React app](http://127.0.0.1:5173). Vite forwards `/api` requests to the
backend. See [frontend configuration](frontend/README.md) for an API URL override
or same-origin hosting. The [API docs](http://127.0.0.1:8000/docs) list endpoints.

The backend is designed for one trusted local user and one server process. Its
index and summaries disappear on restart or clear. The React chat log lives in
the current tab, and questions are evaluated independently. Keep both services
on loopback. For a different trusted local frontend origin or host, set the
comma-separated `SENTINEL_ALLOWED_ORIGINS` or `SENTINEL_ALLOWED_HOSTS` variables
before starting the backend. These variables do not provide authentication.

## What the pipeline does

PyMuPDF extracts text by page. Overlapping chunks feed a MiniLM embedding model,
a FAISS index, and a BM25 lexical index. A cross-encoder reranks the combined
candidates. FLAN-T5 drafts an answer from the excerpts in its prompt, then checks
whether those excerpts support the draft. When the draft is declined, the app shows
**Insufficient evidence** and omits answer citations. The retrieval drawer still
shows candidate passages. The contradiction model compares passages from different
documents, and flagged pairs appear side by side. BART summarizes an opening
excerpt for longer documents.

Uploads accept searchable PDFs up to 20 MiB, 500 pages, and two million extracted
characters. Password-protected and image-only PDFs are rejected. Uploads use
temporary files that are cleaned up after processing. If a filename is already
indexed, the API returns the original summary. Rename a different document with
the same name before uploading it. `GET /health` reports model readiness and
whether inference is busy. `GET /summary?filename=…` returns a cached summary.

## Validate and evaluate

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-eval.txt -r requirements-ui.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/audit_dependencies.py --check-installed
```

Run `npm test`, `npm run lint`, `npm run build`, and `npm audit` from `frontend/`.
The Python unit suite runs without downloading models. To exercise the real
pipeline with locally cached models and generated sample PDFs, run
`.\.venv\Scripts\python.exe scripts/smoke_inference.py` from the repository root.
The `--check-installed` audit expects the complete dependency set installed above.
`constraints.txt` pins that environment. It is a version snapshot without package
hashes or model revision pins. The audit queries public PyPI advisory records.

The evaluation command builds a new index from the supplied PDF folder. Provide a
JSON array of records with `query` and `expected_answer` strings, for example
`[{"query":"How many samples were measured?","expected_answer":"Twelve."}]`.
ROUGE and embedding similarity measure overlap. They cannot establish factual
accuracy or citation quality.

The [public PDF benchmark](benchmarks/README.md) compares keyword, semantic,
and hybrid retrieval on hand-labeled citation, conflict, and no-answer cases.

```powershell
.\.venv\Scripts\python.exe evaluate_rag.py --pdf-dir path/to/pdfs --dataset questions.json --output results.json
```

The optional legacy UI can run with
`.\.venv\Scripts\python.exe -m streamlit run ui/app.py` after installing
`requirements-ui.txt`. Set `SENTINEL_API_URL` to override its backend address.

See [DEVELOPMENT.md](DEVELOPMENT.md) for audit findings, verified changes, and the
roadmap. See [AGENTS.md](AGENTS.md) for repository working instructions.
