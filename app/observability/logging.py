"""Structured JSON logging for easy trace_id correlation in the VS Code terminal."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_logger = logging.getLogger("calscan")
if not _logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log_event(level: str, event: str, **fields: Any) -> None:
    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "event": event,
        **{k: v for k, v in fields.items() if v is not None},
    }
    line = json.dumps(payload, default=str)
    log_fn = getattr(_logger, level.lower(), _logger.info)
    log_fn(line)
