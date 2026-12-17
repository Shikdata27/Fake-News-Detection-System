"""FastAPI service.   uvicorn fakenews.service.api:app --port 8000

POST /v1/verify       {"text": "..."} and/or {"url": "https://..."}  -> VerifyResponse
POST /v1/verify/pdf   multipart form, field "file" (5 MB, 30 pages)  -> VerifyResponse
GET  /health      what is loaded and whether verdicts can be given

The contract is in schemas.py; `python -m fakenews.service.openapi` writes docs/openapi.json.
Browsers on another origin are refused unless it is listed in FN_CORS.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from fakenews import __version__
from fakenews.ingest import news
from fakenews.retrieval.index import MODEL_NAME as RETRIEVAL_MODEL
from fakenews.service import schemas as s
from fakenews.service.contract import to_response
from fakenews.service.fetch import FetchError, fetch_article
from fakenews.service.pdf import MAX_PDF_BYTES, PdfError, extract_pdf
from fakenews.service.pipeline import MODEL_FILE, Verifier
from fakenews.service.web import (
    ApiError,
    BodyLimit,
    RequestContext,
    allowed_origins,
    install_error_handlers,
    request_id,
)

MAX_TEXT = s.MAX_TEXT
MAX_JSON_BODY = 256_000   # 20,000 characters fit even when every one is \u-escaped
MAX_PDF_BODY = MAX_PDF_BYTES + 64_000   # room for the multipart wrapping
RATE_PER_MIN = int(os.getenv("FN_RATE_PER_MIN", "30"))
log = logging.getLogger(__name__)
_state: dict = {}
_hits: dict[str, list[float]] = {}


def _file_id(path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        verifier = Verifier()
        verifier.warmup()   # load both models now, not on the first request
        _ = verifier.index.index_id
        _state["verifier"] = verifier
        _state["classifier_id"] = _file_id(MODEL_FILE) if verifier.model is not None else None
    except Exception:       # keep serving /health, so the reason is visible
        log.exception("The verifier could not be started")
        _state.pop("verifier", None)
    yield


def _verifier() -> Verifier:
    verifier = _state.get("verifier")
    if verifier is None or len(verifier.index.meta) == 0:
        raise ApiError(s.ErrorCode.service_not_ready, "The fact-check index is not loaded.")
    return verifier


def _rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "?"
    now = time.time()
    q = [t for t in _hits.get(ip, []) if now - t < 60]
    if len(q) >= RATE_PER_MIN:
        wait = max(1, math.ceil(60 - (now - q[0]))) if q else 60
        raise ApiError(s.ErrorCode.rate_limited, "Rate limit exceeded; retry in a minute.",
                       headers={"Retry-After": str(wait)})
    q.append(now)
    _hits[ip] = q


def build_meta(verifier: Verifier, started: float) -> s.Meta:
    classifier_id = _state.get("classifier_id") or _file_id(MODEL_FILE)
    return s.Meta(
        latency_ms=int((time.time() - started) * 1000), app_version=__version__,
        index_id=getattr(verifier.index, "index_id", None), index_size=len(verifier.index.meta),
        retrieval_model=RETRIEVAL_MODEL, nli_model=getattr(verifier.scorer, "model_name", None),
        nli_revision=getattr(verifier.scorer, "revision", None),
        classifier_id=classifier_id if verifier.model is not None else None)


def respond(request: Request, verifier: Verifier, text: str, *, input_type: s.InputType,
            url: str | None = None, title: str = "", truncated: bool = False) -> s.VerifyResponse:
    started = time.time()
    result = verifier.verify(text, url=url, title=title)
    return to_response(result, request_id=request_id(request), input_type=input_type, url=url,
                       title=title, truncated=truncated, meta=build_meta(verifier, started))


def errors(*statuses: int) -> dict:
    return {status: {"model": s.ErrorResponse} for status in statuses}


router = APIRouter()


@router.get("/health", response_model=s.HealthResponse, operation_id="health",
            responses={503: {"model": s.HealthResponse}})
def health(response: Response):
    v = _state.get("verifier")
    ready = v is not None and len(v.index.meta) > 0
    validator = bool(ready and v.scorer.available and getattr(v.scorer, "healthy", True))
    if not ready:
        response.status_code = 503
    return s.HealthResponse(
        status="unavailable" if not ready else "ok" if validator else "degraded",
        version=__version__,
        components=s.Components(
            index=s.IndexStatus(ready=ready, size=len(v.index.meta) if ready else 0,
                                id=getattr(v.index, "index_id", None) if ready else None),
            validator=s.ComponentStatus(ready=validator),
            style_classifier=s.ComponentStatus(ready=bool(v is not None and v.model is not None))))


@router.post("/v1/verify", response_model=s.VerifyResponse, operation_id="verify",
             responses=errors(413, 422, 429, 500, 503))
def verify(req: s.VerifyRequest, request: Request):
    _rate_limit(request)
    v = _verifier()
    text, url = (req.text or "").strip(), req.url
    if text:
        return respond(request, v, text, input_type=s.InputType.text, url=url)
    try:
        art = fetch_article(url)
    except FetchError as e:
        raise ApiError(s.ErrorCode(e.code), str(e)) from e
    return respond(request, v, art.text[:MAX_TEXT], input_type=s.InputType.url, url=art.url,
                   title=art.title, truncated=len(art.text) > MAX_TEXT)


@router.post("/v1/verify/pdf", response_model=s.VerifyResponse, operation_id="verifyPdf",
             responses=errors(400, 413, 415, 422, 429, 500, 503))
def verify_pdf(request: Request, file: Annotated[UploadFile, File(description="A PDF of at most 5 MB")]):
    _rate_limit(request)
    v = _verifier()
    try:
        text, truncated = extract_pdf(file.file.read(MAX_PDF_BYTES + 1))
    except PdfError as e:
        raise ApiError(e.code, str(e)) from e
    return respond(request, v, text, input_type=s.InputType.pdf, truncated=truncated)


@router.get("/v1/latest", response_model=s.LatestResponse, operation_id="latest",
            responses=errors(422, 429, 500))
def latest_articles(request: Request, limit: Annotated[int, Query(ge=1, le=50)] = 20):
    _rate_limit(request)
    return s.LatestResponse(items=news.latest(limit, news.DB))


def create_app(cors_origins: list[str] | None = None) -> FastAPI:
    origins = allowed_origins(os.getenv("FN_CORS")) if cors_origins is None else cors_origins
    app = FastAPI(title="Fake News Verification API", version=__version__, lifespan=lifespan)
    app.include_router(router)
    install_error_handlers(app)
    # added from the inside out: CORS must be outermost so that every response gets its headers
    app.add_middleware(BodyLimit, limits={"/v1/verify/pdf": MAX_PDF_BODY}, default=MAX_JSON_BODY)
    app.add_middleware(RequestContext)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], expose_headers=["X-Request-ID", "Retry-After"])
    return app


app = create_app()
