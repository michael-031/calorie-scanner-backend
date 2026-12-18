"""Thread-safe in-memory metrics registry for HTTP routes and Pipeline C stages."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StatBucket:
    calls: int = 0
    errors: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    last_error: Optional[str] = None

    def record(self, duration_ms: float, *, is_error: bool = False, error_msg: Optional[str] = None) -> None:
        self.calls += 1
        self.total_ms += duration_ms
        if duration_ms > self.max_ms:
            self.max_ms = duration_ms
        if is_error:
            self.errors += 1
            if error_msg:
                self.last_error = error_msg

    def to_dict(self) -> dict:
        avg_ms = round(self.total_ms / self.calls, 2) if self.calls else 0.0
        return {
            "calls": self.calls,
            "errors": self.errors,
            "avg_ms": avg_ms,
            "max_ms": round(self.max_ms, 2),
            "last_error": self.last_error,
        }


@dataclass
class MetricsRegistry:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _http_routes: dict[str, StatBucket] = field(default_factory=dict)
    _pipeline_stages: dict[str, StatBucket] = field(default_factory=dict)

    def record_http(self, route_key: str, duration_ms: float, status_code: int) -> None:
        with self._lock:
            bucket = self._http_routes.setdefault(route_key, StatBucket())
            bucket.record(duration_ms, is_error=status_code >= 400)

    def record_stage(
        self,
        stage_name: str,
        duration_ms: float,
        *,
        is_error: bool = False,
        error_msg: Optional[str] = None,
    ) -> None:
        with self._lock:
            bucket = self._pipeline_stages.setdefault(stage_name, StatBucket())
            bucket.record(duration_ms, is_error=is_error, error_msg=error_msg)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "http_routes": {k: v.to_dict() for k, v in self._http_routes.items()},
                "pipeline_stages": {k: v.to_dict() for k, v in self._pipeline_stages.items()},
            }

    def reset(self) -> None:
        with self._lock:
            self._http_routes.clear()
            self._pipeline_stages.clear()


metrics = MetricsRegistry()
