"""HTTP plumbing for the API: one error shape, request IDs, body limits and CORS origins."""
from __future__ import annotations

import logging
import uuid
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from fakenews.service.schemas import ErrorBody, ErrorCode, ErrorDetail, ErrorResponse

log = logging.getLogger(__name__)

STATUS = {
    ErrorCode.invalid_request: 422, ErrorCode.input_too_long: 422, ErrorCode.payload_too_large: 413,
    ErrorCode.url_not_allowed: 422, ErrorCode.url_unreachable: 422, ErrorCode.url_not_article: 422,
    ErrorCode.unsupported_file_type: 415, ErrorCode.pdf_unreadable: 422, ErrorCode.pdf_no_text: 422,
    ErrorCode.not_found: 404, ErrorCode.method_not_allowed: 405, ErrorCode.rate_limited: 429,
    ErrorCode.internal_error: 500, ErrorCode.service_not_ready: 503,
}
_FROM_STATUS = {400: ErrorCode.invalid_request, 404: ErrorCode.not_found,
                405: ErrorCode.method_not_allowed, 413: ErrorCode.payload_too_large}


class ApiError(Exception):
    def __init__(self, code: ErrorCode, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.code, self.message, self.headers = code, message, headers


def error_response(code: ErrorCode, message: str, request_id: str, *, status: int | None = None,
                   details: list[ErrorDetail] | None = None,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, request_id=request_id,
                                         details=details))
    return JSONResponse(body.model_dump(mode="json"), status_code=status or STATUS[code],
                        headers=headers)


def request_id(request: Request) -> str:
    return request.scope.get("state", {}).get("request_id", "")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api(request: Request, exc: ApiError):
        return error_response(exc.code, exc.message, request_id(request), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        # never echo the submitted values back
        details = [ErrorDetail(field=".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]),
                               problem=e["msg"]) for e in errors]
        too_long = any(e["type"] == "string_too_long" and e["loc"][-1] == "text" for e in errors)
        code = ErrorCode.input_too_long if too_long else ErrorCode.invalid_request
        message = "The text is too long." if too_long else "The request is not valid."
        return error_response(code, message, request_id(request), details=details)

    @app.exception_handler(HTTPException)
    async def _http(request: Request, exc: HTTPException):
        code = _FROM_STATUS.get(exc.status_code, ErrorCode.internal_error)
        return error_response(code, str(exc.detail), request_id(request), status=exc.status_code,
                              headers=exc.headers)


class RequestContext:
    """Give every request an ID, and turn unexpected errors into the usual error shape.

    It sits inside the CORS middleware, so a browser can read even a 500.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid
        started = False

        async def send_with_id(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = [*message.get("headers", []), (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            log.exception("Request %s failed", rid)
            if started:
                raise
            response = error_response(ErrorCode.internal_error, "Something went wrong on the server.", rid)
            await response(scope, receive, send_with_id)


class _TooLarge(HTTPException):
    def __init__(self):
        super().__init__(413, "The request body is too large.")


class BodyLimit:
    """Refuse oversized bodies before they are buffered or written to disk."""

    def __init__(self, app, limits: dict[str, int], default: int):
        self.app, self.limits, self.default = app, limits, default

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.limits.get(scope["path"], self.default)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            rid = scope.get("state", {}).get("request_id", "")
            response = error_response(ErrorCode.payload_too_large, "The request body is too large.", rid)
            return await response(scope, receive, send)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _TooLarge()   # an HTTPException, so FastAPI passes it on unchanged
            return message

        await self.app(scope, counted, send)


def allowed_origins(raw: str | None) -> list[str]:
    """Parse `FN_CORS`: comma-separated exact origins. Empty means no cross-origin access."""
    origins = [o.strip().rstrip("/") for o in (raw or "").split(",") if o.strip()]
    for origin in origins:
        parts = urlsplit(origin)
        if ("*" in origin or parts.scheme not in ("http", "https") or not parts.netloc
                or parts.path or parts.query or parts.fragment or parts.username is not None):
            raise ValueError(f"FN_CORS: {origin!r} is not an exact origin such as https://app.example.org "
                             "(wildcards are not allowed)")
    return origins
