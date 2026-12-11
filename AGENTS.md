# Project instructions

## Purpose and architecture

Sentinel is a local, single-user PDF research assistant. `api/main.py` serves a
FastAPI API; `src/` implements extraction, hybrid FAISS/BM25 retrieval, reranking,
generative QA, summaries, and NLI. `frontend/` is the primary React/Vite client.
`ui/app.py` is an optional Streamlit client. `evaluate_rag.py` runs explicit
corpus-based quality evaluations. The index and chat history are not durable.

## Working rules

- Work on a `codex/` improvement branch. Never push to main or perform destructive
  operations without explicit approval. Preserve pre-existing user changes.
- Do not edit or commit `Project_Report.txt` or the user's PDFs unless requested.
- Keep `DEVELOPMENT.md` current with findings, completed work, verification results,
  limitations, and follow-up priorities. Distinguish measured results from claims.
- Keep generated files, model weights, uploads, credentials, local environments,
  and caches out of Git. Never print secrets during audits.
- Keep the default server bound to loopback. This is one shared in-memory corpus,
  not an authenticated multi-tenant service. Do not advertise public deployment
  without authentication, isolation, and resource controls.
- Treat uploaded filenames, PDF text, and model output as untrusted. Never use a
  client filename as a filesystem destination or render it as unescaped HTML.
- Bound request size and inference inputs; validate before mutating shared state.
  Serialize model/index access and keep blocking inference off the ASGI event loop.
- Preserve existing API fields when possible. Return actionable HTTP errors and
  consistent empty results. Ensure summaries and citations describe actual behavior.
- Do not download model weights or contact services in unit tests. Inject fake
  models/pipelines for deterministic tests; label real inference smoke tests clearly.
- Use the frontend lockfile with `npm ci`; declare Python dependencies explicitly.
  Avoid unrelated upgrades and verify advisories before claiming vulnerabilities.

## Verification

Run backend regression tests with `python -m unittest discover -s tests -v`.
Run frontend `npm test`, `npm run lint`, and `npm run build` from `frontend/`.
Run `python -m pip check` and `npm audit` when changing dependencies. See the README
for the tested environment, installation, application startup, and evaluation.
When sandbox process creation blocks Vite config bundling, use
`npm run build -- --configLoader native` and report that distinction.

Before handing off, inspect `git diff --check`, the diff, and `git status`.
Record any unrun checks, model/download limitations, and residual risks honestly.
