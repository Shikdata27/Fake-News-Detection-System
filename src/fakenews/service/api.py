"""FastAPI service.   uvicorn fakenews.service.api:app --port 8000

POST /v1/verify   {"text": "..."} or {"url": "https://..."}  -> structured verdict + evidence
GET  /health      liveness + what is loaded
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from fakenews import __version__
from fakenews.service.fetch import FetchError, fetch_article
from fakenews.service.pipeline import Verifier

MAX_TEXT = 20_000
RATE_PER_MIN = int(os.getenv("FN_RATE_PER_MIN", "30"))
_state: dict = {}
_hits: dict[str, list[float]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["verifier"] = Verifier()
    _state["verifier"].warmup()   # load both models now, not on the first request
    yield


app = FastAPI(title="Fake News Verification API", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("FN_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


class VerifyRequest(BaseModel):
    text: str | None = Field(None, max_length=MAX_TEXT)
    url: str | None = Field(None, max_length=2048)

    @model_validator(mode="after")
    def _one_input(self):
        if not (self.text and self.text.strip()) and not self.url:
            raise ValueError("provide `text` or `url`")
        return self


def _rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "?"
    now = time.time()
    q = [t for t in _hits.get(ip, []) if now - t < 60]
    if len(q) >= RATE_PER_MIN:
        raise HTTPException(429, "Rate limit exceeded; retry in a minute")
    q.append(now)
    _hits[ip] = q


@app.get("/health")
def health():
    v: Verifier = _state["verifier"]
    loaded = v.scorer.available
    healthy = loaded and getattr(v.scorer, "healthy", True) and len(v.index.meta) > 0
    # still HTTP 200: the service answers, but "degraded" means it cannot give verdicts
    return {"status": "ok" if healthy else "degraded", "version": __version__,
            "index_size": int(len(v.index.meta)), "classifier_loaded": v.model is not None,
            "validator_loaded": loaded}


@app.post("/v1/verify")
def verify(req: VerifyRequest, request: Request):
    _rate_limit(request)
    v: Verifier = _state["verifier"]
    text, title, url = (req.text or "").strip(), "", req.url
    if not text:
        try:
            art = fetch_article(req.url)
        except FetchError as e:
            raise HTTPException(422, str(e)) from e
        text, title, url = art.text[:MAX_TEXT], art.title, art.url
    t0 = time.time()
    res = v.verify(text, url=url, title=title).to_dict()
    res["latency_ms"] = int((time.time() - t0) * 1000)
    return res
