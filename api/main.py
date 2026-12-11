"""Local, single-process API for Sentinel's in-memory research corpus."""

from contextlib import asynccontextmanager, contextmanager
import logging
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

# Support `python api/main.py` and `python -m uvicorn api.main:app`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_QUERY_LENGTH = 2000
DEFAULT_ORIGINS = tuple(
    f"http://{host}:{port}"
    for host in ("localhost", "127.0.0.1")
    for port in (5173, 4173, 8000)
)


def _environment_list(name, default):
    value = os.getenv(name)
    return tuple(item.strip() for item in value.split(",") if item.strip()) if value else default


class RequestPolicyMiddleware:
    """Bound whole request bodies before multipart parsing, including chunked uploads."""

    def __init__(self, app, *, allowed_origins, max_upload_bytes):
        self.app = app
        self.allowed_origins = set(allowed_origins)
        self.max_request_bytes = max_upload_bytes + 64 * 1024

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {key.lower(): value for key, value in scope["headers"]}
        method = scope["method"]
        if method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = headers.get(b"origin")
            if origin is not None and origin.decode("latin-1") not in self.allowed_origins:
                return await JSONResponse({"detail": "Origin is not allowed."}, status_code=403)(scope, receive, send)
        if method not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        is_upload = scope["path"].rstrip("/") == "/upload_pdf"
        content_type = headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower()
        if is_upload and content_type != b"multipart/form-data":
            return await JSONResponse({"detail": "Use multipart/form-data for PDF uploads."}, status_code=415)(scope, receive, send)
        limit = self.max_request_bytes if is_upload else 16 * 1024
        if b"content-length" in headers:
            try:
                length = int(headers[b"content-length"])
                if length < 0:
                    raise ValueError
            except ValueError:
                return await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
            if length > limit:
                return await JSONResponse({"detail": "Request exceeds the size limit."}, status_code=413)(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                return await JSONResponse({"detail": "Request exceeds the size limit."}, status_code=413)(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH, strict=True)


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    retrieved_chunks: list[dict]
    contradictions: list[dict]
    status: str = "answered"


def validate_filename(filename):
    """Validate a display name; never use it as an on-disk destination."""
    if (
        not filename
        or len(filename) > 255
        or any(char in filename for char in ("/", "\\", ":"))
        or any(ord(char) < 32 or ord(char) == 127 for char in filename)
        or not filename.lower().endswith(".pdf")
        or not filename[:-4].strip(" .")
    ):
        raise HTTPException(status_code=400, detail="Provide a plain PDF filename without paths or control characters.")
    return filename


def _load_pipeline():
    # API imports and OpenAPI generation must not initialize/download models.
    from src.retrieval import RAGPipeline
    return RAGPipeline()


def create_app(*, pipeline_factory=None, upload_dir=None, max_upload_bytes=MAX_UPLOAD_BYTES,
               allowed_origins=None, allowed_hosts=None):
    factory = pipeline_factory or _load_pipeline
    temporary_uploads = Path(upload_dir) if upload_dir is not None else PROJECT_ROOT / "data" / "runtime_uploads"
    origins = tuple(allowed_origins) if allowed_origins is not None else _environment_list("SENTINEL_ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    hosts = tuple(allowed_hosts) if allowed_hosts is not None else _environment_list("SENTINEL_ALLOWED_HOSTS", ("localhost", "127.0.0.1", "[::1]"))
    if "*" in origins or "*" in hosts:
        raise ValueError("Use explicit allowed origins and hosts, not wildcards.")
    if max_upload_bytes <= 0:
        raise ValueError("max_upload_bytes must be positive")

    @asynccontextmanager
    async def lifespan(application):
        temporary_uploads.mkdir(parents=True, exist_ok=True)
        application.state.pipeline = factory()
        try:
            yield
        finally:
            application.state.pipeline = None

    application = FastAPI(title="Sentinel AI Research Assistant", lifespan=lifespan)
    application.state.pipeline = None
    application.state.operation_lock = Lock()
    application.add_middleware(RequestPolicyMiddleware, allowed_origins=origins, max_upload_bytes=max_upload_bytes)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    application.add_middleware(
        CORSMiddleware, allow_origins=list(origins), allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
    )

    @contextmanager
    def pipeline_operation():
        pipeline = application.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="The research engine is not ready.")
        if not application.state.operation_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="The research engine is busy. Wait for the current operation to finish.")
        try:
            yield pipeline
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Research engine operation failed")
            raise HTTPException(status_code=500, detail="The research engine could not complete the operation. Check the server log.") from exc
        finally:
            application.state.operation_lock.release()

    @application.get("/health")
    async def health():
        ready = application.state.pipeline is not None
        return JSONResponse(
            {"status": "online" if ready else "offline", "busy": application.state.operation_lock.locked()},
            status_code=200 if ready else 503,
        )

    @application.get("/system_telemetry")
    def system_telemetry():
        with pipeline_operation() as pipeline:
            store = pipeline.vector_store
            names = sorted(pipeline.documents_processed)
            return {
                "status": "online", "documents_indexed": len(names),
                "document_names": names, "total_chunks_in_memory": len(store.metadata),
                "vector_dimension": store.embedding_dim, "faiss_index_size": store.index.ntotal,
                "memory_sample": store.metadata[0] if store.metadata else None,
            }

    @application.delete("/clear_memory")
    def clear_memory():
        with pipeline_operation() as pipeline:
            pipeline.clear_memory()
        return {"status": "success", "message": "In-memory index and summaries cleared."}

    @application.post("/upload_pdf")
    def upload_pdf(file: UploadFile = File(...)):
        filename = validate_filename(file.filename)
        if file.size is not None and file.size > max_upload_bytes:
            raise HTTPException(status_code=413, detail="PDF exceeds the file size limit (20 MiB by default).")
        with pipeline_operation() as pipeline:
            temporary_path = None
            try:
                header = file.file.read(1024)
                if b"%PDF-" not in header:
                    raise HTTPException(status_code=400, detail="The uploaded file is not a PDF.")
                file.file.seek(0)
                with tempfile.NamedTemporaryFile(dir=temporary_uploads, suffix=".pdf", delete=False) as buffer:
                    temporary_path = Path(buffer.name)
                    size = 0
                    while chunk := file.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > max_upload_bytes:
                            raise HTTPException(status_code=413, detail="PDF exceeds the file size limit.")
                        buffer.write(chunk)
                result = pipeline.process_document(str(temporary_path), filename)
                if result.get("status") == "error":
                    raise HTTPException(status_code=422, detail=result.get("message", "The PDF could not be indexed."))
                return {"filename": filename, "result": result}
            finally:
                file.file.close()
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    @application.post("/query", response_model=QueryResponse)
    def query_system(request: QueryRequest):
        with pipeline_operation() as pipeline:
            return QueryResponse(**pipeline.query(request.query))

    @application.get("/summary")
    def get_summary(filename: str):
        with pipeline_operation() as pipeline:
            summary = pipeline.get_summary(filename)
            if summary is None:
                raise HTTPException(status_code=404, detail="Document is not indexed.")
            return {"status": "success", "filename": filename, "summary": summary}

    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("SENTINEL_HOST", "127.0.0.1"), port=int(os.getenv("SENTINEL_PORT", "8000")))
