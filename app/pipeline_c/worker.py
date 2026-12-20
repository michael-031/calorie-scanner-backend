"""Single-slot warm worker & lazy RAM/VRAM eviction helper (OPT-10).

In `WORKER_MODE=process`, runs heavy ML/CV jobs inside one isolated child process so
the FastAPI API process stays < 150 MB RAM on 8 GB hosts while still keeping models
warm between scans. Evicts cached GPU/CPU models when free RAM drops below threshold.
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import settings

_POOL: Optional[ProcessPoolExecutor] = None


def get_free_ram_gb() -> float:
    """Estimate currently available system RAM in GB (stdlib-only, Windows + Linux)."""
    try:
        import psutil  # type: ignore

        return float(psutil.virtual_memory().available) / (1024.0 ** 3)
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / (1024.0 ** 3)
        except Exception:
            return 8.0
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            try:
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / (1024.0 ** 2)
            except Exception:
                pass
    return 8.0


def maybe_evict_models(min_free_ram_gb: Optional[float] = None, force: bool = False) -> bool:
    """Evict cached ML models when free RAM drops below `min_free_ram_gb`."""
    threshold = min_free_ram_gb if min_free_ram_gb is not None else settings.min_free_ram_gb
    if not force and get_free_ram_gb() >= threshold:
        return False

    try:
        from app.pipeline_c.metric_depth import evict_depth_model

        evict_depth_model()
    except Exception:
        pass

    try:
        from app.pipeline_c.food_mask import evict_sam_model

        evict_sam_model()
    except Exception:
        pass

    try:
        from app.pipeline_c.stage2_poses import evict_gpu_sfm_models

        evict_gpu_sfm_models()
    except Exception:
        pass

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return True


def _get_pool() -> ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=1)
    return _POOL


async def run_in_worker(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Execute a blocking ML stage via the single-slot worker pool (or thread in inline mode)."""
    if settings.worker_mode.strip().lower() == "process" and not kwargs:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_get_pool(), fn, *args)
    return await asyncio.to_thread(fn, *args, **kwargs)


def shutdown_worker() -> None:
    """Shut down the worker process pool cleanly during API teardown."""
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = None
