"""FastAPI entrypoint for Calorie & Nutrition Scanner API (v0.3 — OPT v1.2)."""

from __future__ import annotations

import importlib.util
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.api.routes_barcode import router as barcode_router
from app.api.routes_label import router as label_router
from app.api.routes_meals import router as meals_router
from app.api.routes_scan import calibration_router, router as scan_router
from app.config import settings
from app.observability.metrics import metrics
from app.observability.middleware import ObservabilityMiddleware
from app.pipeline_c.worker import shutdown_worker
from app.schemas import HealthResponse
from app.services.http_client import close_http_client
from app.services.meal_log import init_db
from app.services.storage import sweep_stale_scratch


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    sweep_stale_scratch()
    yield
    await close_http_client()
    shutdown_worker()


app = FastAPI(
    title="Calorie & Nutrition Scanner API — Pipeline C",
    version="0.3.0",
    description="Whole Foods & Plated Meals AI Recognition + 3D Volume + Daily Calorie Deficit Log",
    lifespan=lifespan,
)

app.add_middleware(ObservabilityMiddleware)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Optional per-device token authentication when API_AUTH_TOKEN is configured (Phase 3 security)
@app.middleware("http")
async def api_token_guard(request: Request, call_next):
    expected = settings.api_auth_token.strip()
    if expected and request.url.path.startswith("/api/"):
        supplied = request.headers.get("X-API-Token", "").strip()
        if supplied != expected:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-API-Token."})
    return await call_next(request)


# Permissive CORS for local Wi-Fi prototyping (laptop <-> Huawei Nova 9)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Trace-ID"],
)

init_db()
app.include_router(scan_router)
app.include_router(calibration_router)
app.include_router(meals_router)
app.include_router(barcode_router)
app.include_router(label_router)


@app.get("/metrics", tags=["Observability"])
async def get_metrics() -> dict:
    """Live HTTP route and Pipeline C stage latency/error metrics."""
    return metrics.snapshot()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_working_pycolmap() -> bool:
    try:
        import pycolmap  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _has_open3d_cuda() -> bool:
    try:
        import open3d as o3d  # type: ignore

        return bool(hasattr(o3d, "core") and o3d.core.cuda.is_available())
    except Exception:
        return False


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    cuda_ok = _has_cuda()
    kornia_ok = _has_module("kornia")
    return HealthResponse(
        status="ok",
        dry_run_mode=settings.dry_run_mode,
        hardware_profile=(
            f"max {settings.max_frames} frames @ {settings.max_frame_height}p | "
            f"sfm={settings.sfm_max_frames}f/{settings.sfm_max_features} | "
            f"engine={settings.default_3d_engine} ({settings.pipeline_exec_mode}) | "
            f"{settings.gsplat_iterations} iters | <= {settings.max_gaussians:,} Gaussians"
        ),
        capabilities={
            "gemini_vision": bool(settings.gemini_api_key.strip()),
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "colmap": shutil.which("colmap") is not None,
            "pycolmap": _has_working_pycolmap(),
            "gpu_opencv_sfm": cuda_ok and kornia_ok and _has_module("cv2"),
            "kornia": kornia_ok,
            "av": _has_module("av"),
            "scipy": _has_module("scipy"),
            "torch": _has_module("torch"),
            "cuda": cuda_ok,
            "gsplat": _has_module("gsplat"),
            "fused_ssim": _has_module("fused_ssim"),
            "open3d": _has_module("open3d"),
            "open3d_cuda": _has_open3d_cuda(),
            "numpy": _has_module("numpy"),
            "rapidocr": _has_module("rapidocr_onnxruntime"),
            "ultralytics": _has_module("ultralytics"),
        },
    )
