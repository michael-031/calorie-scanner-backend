# Calorie Scanner Backend (Pipeline C — Whole Foods & 3DGS Volume)

FastAPI + Python ML backend for **Pipeline C** (Whole Foods, Fruits & Plated Meals):
- **Fast Mode:** Single photo → food detection (YOLOv8n / fallback) + standard serving calorie lookup.
- **3DGS Mode:** 3–5s orbit video → FFmpeg (30 frames @ 720p) → COLMAP sparse + scale recovery → `gsplat` (7,000 iters) → Open3D plane removal & volume (cm³) → weight (g) & USDA calories.

Designed to run locally on **Windows 11 + RTX 4050 (6 GB VRAM) + 8 GB RAM** using subprocess isolation between stages, and structured for future deployment to serverless GPU platforms (Modal / Runpod / Cloud Run GPU).

## Quick Start (API + Dry-Run Test)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn python-multipart pydantic pydantic-settings httpx
copy .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- Health check: `http://localhost:8000/health`
- Interactive Swagger docs: `http://localhost:8000/docs`

## Full 3DGS Prototype (CLI)

Once CUDA 12.4, PyTorch, `gsplat`, COLMAP, and Open3D are installed (see `PIPELINE_C_SETUP_GUIDE.md`), set `DRY_RUN_MODE=false` in `.env` and run:

```powershell
python scripts/run_local_prototype.py --video data/sample_apple.mp4 --food-label apple --reference-cm 5.0
```
