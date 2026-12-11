# Development roadmap and progress

## Audit baseline — 2026-12-11

Branch: `codex/project-hardening`, based on `47d1456` (`main` and locally known
`origin/main`). No remote fetch/push or changes to main. Three commits exist in the
local history. The existing untracked `Project_Report.txt` and three ignored PDFs
are user-owned and preserved. All application source, frontend assets/configuration,
dependency manifests, tracked files, local Git history, and setup documentation
were reviewed. No existing tests, CI, project instructions, or progress tracker.

Architecture: React client → FastAPI → PyMuPDF → overlapping word chunks →
SentenceTransformer embeddings → in-memory FAISS and BM25 → CrossEncoder reranking
→ FLAN-T5 QA and NLI conflict analysis. BART supplies upload summaries. An optional
Streamlit client calls the same API. Five models load at startup. There is no
database, authentication, document ownership, background job queue, or durable index.

### Findings

| Priority | Area | Finding at baseline |
| --- | --- | --- |
| P0 | Upload security | Client filename is joined directly to the upload directory, permitting path traversal/overwrite. No byte/page/text limits; malformed files surface as server errors. |
| P1 | API boundaries | Binds all interfaces, wildcard credentialed CORS, unauthenticated shared corpus and clear endpoint, telemetry exposes source text. |
| P1 | API availability | Blocking ML/PDF work inside async endpoints blocks the event loop. No concurrency policy, health probe, or graceful busy response. |
| P1 | Empty queries | Empty-index result omits `retrieved_chunks`, causing `/query` to raise KeyError. Whitespace and excessive queries are accepted. |
| P1 | QA | Braces in a question are interpreted by `str.format`; token-budget fallback can overflow the model input. |
| P1 | Ingestion state | Vectors and document name commit before summary generation; failure leaves a partial success that cannot be retried normally. |
| P1 | Contradictions | Numeric NLI labels never map due to case mismatch; manually concatenated pairs lack token truncation. |
| P1 | Frontend | Offline telemetry crashes; clearing during upload/query can restore stale results; fixed localhost API breaks alternative origins. |
| P2 | Chunk/index correctness | Invalid overlap can hang; redundant trailing chunks; unchecked vector dimensions/count/finite values; failed BM25 construction leaves mutated state. |
| P2 | Evidence quality | Citations include retrieved context discarded by QA truncation; summary covers only an initial excerpt; no groundedness guarantee or calibrated relevance threshold. |
| P2 | Evaluation | Starts a fresh pipeline but never ingests PDFs; hardcoded answers produce meaningless empty-index scores. |
| P2 | Legacy UI | Untrusted answers/citations interpolated into HTML; HTTP requests have no timeout. |
| P2 | Dependencies | Every Python requirement is unversioned; direct imports rely on transitive packages; model revisions float; no reproducible install or CI. |
| P2 | UX/accessibility | Failed question text lost; errors hidden; keyboard upload unavailable; no query label/live status/mobile rules. Summaries discarded. |
| P3 | Retrieval cost | Candidate expansion repeated twice; unstable set ordering; eager loading and repeated BM25 rebuilding. |
| P3 | Documentation | Claims about persistent memory, RAM telemetry, guaranteed accuracy, cross-page chunks, and summary retrieval exceed implementation. Template frontend documentation remains. |

Baseline checks: Python 3.14.3, Node 24.15.0, npm 11.12.1. `pip check` passes.
Frontend lint fails with three errors. Vite build passes using native config loading;
default config bundling encounters sandbox `spawn EPERM`. npm audit reports zero
known vulnerabilities across 167 dependencies. A bounded scan of 34 historical blobs
found no credential/private-key patterns; this is not proof that no secrets exist.
Python advisory audit and real inference validation are tracked below.

## Implementation plan

### Portfolio target

Demonstrate a reproducible workflow for comparing evidence across PDFs. A reviewer
should be able to run the app on a small public corpus, inspect exact source pages,
and see where the answer is supported, disputed, or missing evidence.

1. Publish a versioned evaluation set with expected answers and source pages.
   Cover direct facts, multi-document comparisons, disagreements, and questions
   the corpus cannot answer. Record model versions and fixed inputs.
2. Compare lexical-only, dense-only, and hybrid retrieval with reranking using
   the same corpus and queries. Report source recall at K, answer correctness,
   conflict precision and recall, abstention accuracy, and median/p95 latency.
   Publish individual failures alongside aggregate results.
3. Add source-page previews, persistent local workspaces, document replacement and
   removal, then measure the improvements before adding more features.
4. Ship a short reproducible demo, architecture diagram, and verified results.
   Keep résumé claims tied to measured results and explain the main trade-offs.

### Phase 1 — Safety and correctness (implemented)

- [x] Safe temporary uploads, bounded requests/PDF extraction and cleanup.
- [x] Loopback defaults, explicit origin/host controls, serialization, health/readiness.
- [x] Empty-query contract, bounded QA prompt, chunk/index validation, correct NLI labels.
- [x] Transactional ingestion, retrievable summaries, explicit duplicate handling.
- [x] Frontend API configuration, guarded operations, actionable errors, accessibility/mobile fixes.
- [x] Safe legacy rendering and an evaluation command that loads its corpus.

### Phase 2 — Repeatable validation (local checks complete)

- [x] Offline API/RAG/frontend regression tests for reproduced failures.
- [x] Declared and pinned dependency baseline, advisory checks, and CI configuration.
- [x] Setup and architecture documentation, including local configuration examples.
- [x] PDF/API integration and cached real-model HTTP smoke test.
- [ ] Observe the workflow on a GitHub runner after publishing the branch.

### Phase 3 — Research quality (planned)

- Token-aware chunking, section-aware PDF extraction, OCR with explicit resource limits.
- Extend prompt provenance to claim-level citation checks. Evaluate answer grounding
  and teach the answer generator to surface disagreements instead of choosing a value.
- Representative evaluation dataset with expected sources, retrieval recall/MRR,
  answer correctness, latency, memory, and versioned model revisions.
- Hierarchical whole-document summaries and calibrated confidence/abstention.
- Model lifecycle optimization: lazy or optional loading, bounded batching, cache budgets.

### Phase 4 — Product and deployment (planned)

- Durable index/document manifest, content hashes, replacement/delete operations,
  restart recovery, and explicit retention policy.
- Authentication and corpus/session isolation before network deployment; quotas,
  cancellation/job queue, request throttling, metrics and structured logs.
- Durable chat with actual conversational retrieval; document browsing and source pages.
- Browser interaction/accessibility suite and tested cross-platform deployment.

## Validation and execution log

- Publication review: GitHub `main` advanced to `dafe910` through PR #1. Its only
  content change reformatted the old README title. The portfolio README retains
  the plain-text title and a single top-level heading.
- Draft PR #2 triggered GitHub CI. The initial frontend job passed its build and
  tests but failed `npm audit`. Refreshed the lockfile within the existing package
  ranges. A clean Windows install, all 9 frontend tests, lint, and the production
  build passed. The refreshed audit reported zero known vulnerabilities.

- Benchmark checkpoint: created `benchmarks/http-rfc-v1.json` with hash-pinned
  public PDFs, eight labeled questions and expected source pages. Added an offline
  three-mode runner and passed three focused tests for retrieval and scoring.
  Real-model results and manual review are recorded in the benchmark section.

- Portfolio checkpoint: the main answer now flags possible source conflicts as
  provisional and names both pages. All 48 backend tests and the cached-model
  HTTP smoke test passed. In the synthetic 12-versus-18 case, both pages were
  visible in the warning above the generated response. The warning reflects a
  passage-level signal. Claim-level reconciliation and a benchmark are pending.

- 2026-12-11: Completed comprehensive audit before implementation; created branch,
  project instructions, this roadmap, and parallel ownership for API, RAG, frontend,
  and dependency work. Baseline defects reproduced without downloading models.
- Resume checkpoint: `codex/project-hardening` remains based on `47d1456`.
  Frontend passed 9 tests, lint, and the standard production build. Fixed the
  remaining lint error by preserving the original fetch/JSON error cause. The
  normal build needed approval to start its worker on this host.
- Dependency checkpoint: updated isolated `.venv` to Transformers 5.10.2 and
  captured 78 installed version pins. `pip check` and the combined requirements
  dry run passed. The [PyPI version advisory audit](https://docs.pypi.org/api/json/)
  found zero matches and zero lookup errors across 78 pins. `npm audit` reported
  zero matches across 167 lockfile dependencies. The Windows snapshot does not
  include hashes and has not been tested on other platforms. GitHub CI is configured
  and has not run remotely.
- Inference checkpoint: the first real query returned HTTP 500 because the current
  Transformers classifier returned a dictionary for one text pair. Updated NLI
  handling to accept that result as well as a one-element list. All 47 backend
  tests passed, including the PDF/API integration and the new response-shape case.
  A repeat run with all five cached models indexed and summarized two synthetic
  PDFs, answered the question with two source pages, and flagged one conflict.
  The direct NLI control returned `contradiction` at 0.9983. The answer selected one
  of the two values, so reconciling conflicting sources remains a quality task.
  Transformers emitted checkpoint/generation configuration warnings without
  preventing generation. No model weights were downloaded for the smoke run.
- Remaining risks: the corpus is per-process, shared, and unauthenticated. The
  local telemetry endpoint still includes a sample passage for compatibility.
  Expose neither it nor the corpus to untrusted clients before adding isolation
  and access controls. Frontend browser interaction and cross-platform deployment
  still need dedicated coverage.

## Public PDF benchmark results — HTTP RFC v1

Ran all 24 queries on CPU using the full [RFC 2616 PDF](https://www.rfc-editor.org/rfc/rfc2616.pdf)
and [RFC 9110 PDF](https://www.rfc-editor.org/rfc/rfc9110.pdf), yielding 714 chunks.
The suite has three fact questions, two comparisons where redirect guidance changed
between RFC versions, and three questions with no answer in the corpus. All search
modes shared the same reranker, five-passage cutoff, generator, and NLI classifier.
See [benchmark instructions](benchmarks/README.md) for PDF hashes, model revisions,
metric definitions, and the command that writes the per-query JSON report.

| Metric | Keyword | Semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Required evidence coverage in top 5 passages | 100% | 70% | 100% |
| Page citation precision on answerable cases | 54.5% (6/11) | 27.3% (3/11) | 54.5% (6/11) |
| Required evidence coverage in cited pages | 70% | 40% | 70% |
| Conflicts with both sides retrieved | 2/2 | 1/2 | 2/2 |
| Conflicts flagged between the expected source pages | 0/2 | 0/2 | 1/2 |
| Direct facts answered correctly, manual review | 2/3 | 2/3 | 2/3 |
| Complete conflict explanations, manual review | 0/2 | 0/2 | 0/2 |
| No-answer cases correctly declined, manual review | 2/3 | 1/3 | 1/3 |
| No-answer cases that still emitted citations | 3/3 | 3/3 | 3/3 |
| Median query time, one run | 6.27 s | 6.43 s | 6.50 s |

- **Citations:** Keyword and hybrid surfaced all required evidence groups before
  generation. Their citations covered 70% of those groups after the context budget.
  All three modes gave 303 instead of 308 for the method-preserving redirect.
- **Conflicts:** Hybrid flagged the labeled 301 pair, but its generated answer
  failed to describe the change. No mode flagged the labeled 302 pair. Every mode
  flagged some disagreement on the straightforward 411 question, whose labeled
  pages agree on the required header.
- **No answer:** Every mode gave an unsupported retry limit for 503. Keyword
  declined the Chrome question, while semantic and hybrid returned unrelated text.
  All modes declined the Jupiter question and still emitted citations.

This is a small diagnostic suite on one topic, with two closely related conflict
cases. Citation precision scores the hand-labeled pages rather than every possible
supporting page or individual claim. The abstention phrase check agreed with the
manual review on these nine outputs. Timings include reranking, generation and NLI
and exclude indexing and model loading. PyMuPDF's extracted text sometimes placed
words such as `MAY` and `MUST` away from their sentences in the newer PDF. The results
support prioritizing evidence selection and abstention before expanding the suite.
All 51 backend tests passed.

### One-day demo pass

Reused the same PDFs, questions, and retrieval settings for all 24 real-model
queries. Added a second FLAN-T5 pass that checks the draft against its supplied
evidence. A declined draft returns an explicit insufficient-evidence status with
no citations. The browser separates candidate passages from cited pages and puts
possible disagreements side by side. When both pages of a flagged pair were
cited, the main view emphasizes the comparison and keeps the draft expandable.

| Metric | Keyword before → after | Semantic before → after | Hybrid before → after |
| --- | ---: | ---: | ---: |
| Correct declines on no-answer cases | 2/3 → 3/3 | 1/3 → 3/3 | 1/3 → 3/3 |
| No-answer cases with citations | 3/3 → 0/3 | 3/3 → 0/3 | 3/3 → 0/3 |
| Page citation precision | 54.5% → 80.0% | 27.3% → 33.3% | 54.5% → 80.0% |
| Required evidence coverage in cited pages | 70% → 40% | 40% → 10% | 70% → 40% |
| Direct facts answered correctly | 2/3 → 1/3 | 2/3 → 0/3 | 2/3 → 1/3 |
| Expected conflict pairs flagged | 0/2 → 0/2 | 0/2 → 0/2 | 1/2 → 1/2 |
| Median query time, one run | 6.27 → 10.24 s | 6.43 → 10.05 s | 6.50 → 10.60 s |

Retrieval coverage was unchanged. The stricter check removed irrelevant citations
on no-answer queries at the cost of withholding some useful answers and taking
longer. All modes declined the unsupported 503 retry count. Hybrid still found
the labeled 301 contrast, but the draft did not explain it. No mode produced a
complete conflict explanation or detected the labeled 302 pair. Browser checks
covered PDF upload, the 411 answer and its source panel, the 301 comparison, and
the Jupiter decline. The cached-model smoke test on synthetic conflicting PDFs
also passed. All 53 backend tests and 9 frontend tests passed. Frontend
lint and production build passed. The raw rerun is saved locally at
`integration-output/http-rfc-v1-demo-results.json`.

## Technical references

- [FastAPI concurrency](https://fastapi.tiangolo.com/async/): synchronous route
  functions run in a worker thread; directly called blocking work in async routes does not.
- [Starlette requests](https://starlette.dev/requests/): multipart limits and upload
  lifecycle. Total request bytes must also be bounded, including file bodies.
