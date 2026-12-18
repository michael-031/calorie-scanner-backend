"""FastAPI entrypoint for Pipeline C (Whole Foods & 3DGS Volume)."""

from __future__ import annotations

import importlib.util
import shutil

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_barcode import router as barcode_router
from app.api.routes_label import router as label_router
from app.api.routes_meals import router as meals_router
from app.api.routes_scan import router as scan_router
from app.config import settings
from app.observability.metrics import metrics
from app.observability.middleware import ObservabilityMiddleware
from app.schemas import HealthResponse
from app.services.meal_log import init_db

app = FastAPI(
    title="Calorie & Nutrition Scanner API — Pipeline C",
    version="0.2.0",
    description="Whole Foods & Plated Meals AI Recognition + 3DGS Volume + Daily Calorie Deficit Log",
)

app.add_middleware(ObservabilityMiddleware)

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
app.include_router(meals_router)
app.include_router(barcode_router)
app.include_router(label_router)


@app.get("/metrics", tags=["Observability"])
async def get_metrics() -> dict:
    """Live HTTP route and Pipeline C stage latency/error metrics."""
    return metrics.snapshot()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        dry_run_mode=settings.dry_run_mode,
        hardware_profile=(
            f"max {settings.max_frames} frames @ {settings.max_frame_height}p | "
            f"{settings.gsplat_iterations} iters | <= {settings.max_gaussians:,} Gaussians"
        ),
        capabilities={
            "gemini_vision": bool(settings.gemini_api_key.strip()),
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "colmap": shutil.which("colmap") is not None,
            "torch": _has_module("torch"),
            "gsplat": _has_module("gsplat"),
            "open3d": _has_module("open3d"),
            "ultralytics": _has_module("ultralytics"),
        },
    )
