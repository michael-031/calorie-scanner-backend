"""CLI entrypoint to test Pipeline C end-to-end on a local test video.

Example:
    python scripts/run_local_prototype.py --video data/sample_apple.mp4 --food-label apple --reference-cm 5.0
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

# Allow running directly via `python scripts/run_local_prototype.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline_c.orchestrator import run_3dgs_pipeline_job
from app.schemas import ScanMode
from app.services.job_store import create_job


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline C locally on a short orbit video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to 3-5s orbit .mp4 video")
    parser.add_argument("--food-label", type=str, default="apple", help="Food label (e.g., apple, banana, cooked rice)")
    parser.add_argument("--reference-cm", type=float, default=5.0, help="Known scale reference width in cm")
    parser.add_argument("--dry-run", action="store_true", help="Simulate 3DGS stages without CUDA/COLMAP")
    args = parser.parse_args()

    if not args.dry_run and not args.video.exists():
        raise SystemExit(f"Video file not found: {args.video}")

    job_id = f"cli_{uuid.uuid4().hex[:8]}"
    create_job(job_id, mode=ScanMode.THREE_DGS, dry_run=args.dry_run)

    estimate = asyncio.run(
        run_3dgs_pipeline_job(
            job_id=job_id,
            video_path=args.video,
            food_label=args.food_label,
            reference_cm=args.reference_cm,
            dry_run=args.dry_run,
        )
    )
    print("\n=== Pipeline C Estimate ===")
    print(estimate.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
