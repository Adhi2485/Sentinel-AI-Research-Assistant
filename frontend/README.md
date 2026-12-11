# Sentinel frontend

React/Vite client for the local, single-user Sentinel PDF research assistant.
Use Node.js 24 and npm, then run from this directory:

```sh
npm ci
npm run dev
```

Start the FastAPI backend separately on `127.0.0.1:8000` (see the root README).
Open the URL printed by Vite. Development requests use `/api`, which Vite proxies
to the backend; the client does not require permissive cross-origin access.

To use another API origin, set `VITE_API_URL` in `frontend/.env.local`, for example:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

This value is public build configuration, not a place for credentials. For a
built client, route `/api/*` to the API with the prefix removed, or configure
`VITE_API_URL` before building. Cross-origin setups need the backend origin
allowlist configured too. This application has a shared in-memory corpus and
is intended for local use; serving static assets does not add authentication.

The client accepts PDFs up to 20 MiB and queries up to 2,000 characters. Upload,
query, and clear operations cannot overlap within this client. Server errors
are displayed and failed queries remain editable. Summaries returned by upload
are available in expandable document cards. Chat and summary cards are held in
browser memory and reset on reload; the backend corpus lasts until it is cleared
or the process restarts.

## Verification

```sh
npm test
npm run lint
npm run build
npm audit
```

Tests exercise the actual API request helper, response normalization, and
operation guard using Node's built-in runner with no model downloads or server.
They do not replace browser interaction tests. If the Windows sandbox prevents
Vite's bundled config loader from spawning, use:

```sh
npm run build -- --configLoader native
```
