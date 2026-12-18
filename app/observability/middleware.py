"""FastAPI middleware injecting X-Trace-ID, structured request logs, and route metrics."""

from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.observability.logging import log_event
from app.observability.metrics import metrics
from app.observability.tracing import new_trace_id, reset_trace_id, set_trace_id


class ObservabilityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        incoming_id = request.headers.get("X-Trace-ID")
        trace_id = incoming_id.strip() if incoming_id else new_trace_id()
        token = set_trace_id(trace_id)
        t0 = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            route_key = f"{request.method} {request.url.path}"
            metrics.record_http(route_key, duration_ms, 500)
            log_event(
                "error",
                "http_request_error",
                trace_id=trace_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
                duration_ms=duration_ms,
                error=str(exc),
            )
            reset_trace_id(token)
            raise

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        route_key = f"{request.method} {request.url.path}"
        metrics.record_http(route_key, duration_ms, response.status_code)
        response.headers["X-Trace-ID"] = trace_id

        log_event(
            "info",
            "http_request",
            trace_id=trace_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        reset_trace_id(token)
        return response
