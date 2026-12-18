"""Request trace context and per-stage span recorder."""

from __future__ import annotations

import contextvars
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Optional

from app.observability.logging import log_event
from app.observability.metrics import metrics
from app.schemas import TraceSpan

_trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def get_trace_id() -> str:
    current = _trace_id_var.get()
    if not current:
        current = new_trace_id()
        _trace_id_var.set(current)
    return current


def set_trace_id(trace_id: str) -> contextvars.Token[str]:
    return _trace_id_var.set(trace_id)


def reset_trace_id(token: contextvars.Token[str]) -> None:
    _trace_id_var.reset(token)


@contextmanager
def trace_stage(
    stage_name: str,
    *,
    job_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    spans_out: Optional[list[TraceSpan]] = None,
) -> Iterator[TraceSpan]:
    """Measure a pipeline stage, emit structured logs, record metrics, and append a TraceSpan."""
    tid = trace_id or get_trace_id()
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    span = TraceSpan(
        stage=stage_name,
        trace_id=tid,
        status="ok",
        started_at=started_at,
        duration_ms=0.0,
    )
    log_event("info", "stage_started", trace_id=tid, job_id=job_id, stage=stage_name)

    try:
        yield span
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.status = "error"
        span.duration_ms = duration_ms
        span.error = str(exc)
        if spans_out is not None:
            spans_out.append(span)
        metrics.record_stage(stage_name, duration_ms, is_error=True, error_msg=str(exc))
        log_event(
            "error",
            "stage_failed",
            trace_id=tid,
            job_id=job_id,
            stage=stage_name,
            duration_ms=duration_ms,
            error=str(exc),
        )
        raise
    else:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.duration_ms = duration_ms
        if spans_out is not None:
            spans_out.append(span)
        metrics.record_stage(stage_name, duration_ms, is_error=False)
        log_event(
            "info",
            "stage_completed",
            trace_id=tid,
            job_id=job_id,
            stage=stage_name,
            duration_ms=duration_ms,
        )
