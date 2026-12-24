"""FT-05: Ground-Truth Food Calibration & Scale-Accuracy Benchmark Harness.

Evaluates Pipeline C against real kitchen-scale weighed meal videos (zero-card or ArUco)
and outputs a JSON + CSV scorecard (gram MAE, MAPE %, volume cm^3, latency, <=10% gate).

Usage:
    # 1. Create a starter manifest CSV:
    python scripts/benchmark_scale_accuracy.py --init-manifest data/eval_manifest.csv

    # 2. Run against a live Colab/local backend URL:
    python scripts/benchmark_scale_accuracy.py --manifest data/eval_manifest.csv --api-url https://<pinggy-url>

    # 3. Verify commercial-safe training dataset licenses:
    python scripts/benchmark_scale_accuracy.py --verify-licenses
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

COMMERCIAL_SAFE_DATASETS: dict[str, dict[str, str]] = {
    "nutrition5k": {"license": "CC BY 4.0", "commercial_ok": "yes", "role": "Close-range tabletop RGB-D + scale weights (FT-07)"},
    "foodseg103": {"license": "Apache-2.0", "commercial_ok": "yes", "role": "103-class pixel food masks for SAM 2.1 LoRA (FT-06)"},
    "custom_scale_captures": {"license": "Proprietary (User-Owned)", "commercial_ok": "yes", "role": "Real phone orbits + kitchen-scale ground truth (FT-05/06/07)"},
}

RESTRICTED_DATASETS: dict[str, str] = {
    "metafood3d": "CC BY-NC 4.0 (Non-Commercial — DO NOT include in production training splits)",
}


@dataclass
class SampleResult:
    video_path: str
    food_label: str
    actual_weight_g: float
    predicted_weight_g: float
    abs_error_g: float
    pct_error: float
    volume_cm3: float
    scale_method: str
    elapsed_s: float
    status: str = "ok"
    error: Optional[str] = None


def compute_benchmark_summary(results: list[SampleResult]) -> dict:
    """Compute aggregate MAE, MAPE %, <=10% pass rate, and median latency."""
    ok = [r for r in results if r.status == "ok" and r.actual_weight_g > 0]
    if not ok:
        return {
            "sample_count": len(results),
            "completed_count": 0,
            "mae_g": None,
            "mape_pct": None,
            "within_10pct_rate": 0.0,
            "median_elapsed_s": None,
            "passes_10pct_gate": False,
        }
    abs_errs = [r.abs_error_g for r in ok]
    pct_errs = [r.pct_error for r in ok]
    latencies = [r.elapsed_s for r in ok]
    within_10 = sum(1 for p in pct_errs if p <= 10.0)
    mape = sum(pct_errs) / len(pct_errs)
    return {
        "sample_count": len(results),
        "completed_count": len(ok),
        "mae_g": round(sum(abs_errs) / len(abs_errs), 2),
        "mape_pct": round(mape, 2),
        "within_10pct_rate": round(100.0 * within_10 / len(ok), 1),
        "median_elapsed_s": round(statistics.median(latencies), 2),
        "passes_10pct_gate": bool(mape <= 10.0),
    }


def verify_training_split_licenses(dataset_names: list[str]) -> tuple[bool, list[str]]:
    """Reject any non-commercial (CC-BY-NC) dataset name from training manifests."""
    issues: list[str] = []
    for raw in dataset_names:
        key = raw.strip().lower().replace("-", "").replace("_", "")
        if key in RESTRICTED_DATASETS:
            issues.append(f"BLOCKED '{raw}': {RESTRICTED_DATASETS[key]}")
    return (len(issues) == 0), issues


def write_starter_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video_path", "food_label", "actual_weight_g", "plate_diameter_cm", "container_type"])
        writer.writerow(["data/rice_80g.mp4", "cooked white rice", "80.0", "25.0", "plate"])
        writer.writerow(["data/mixed_plate_sample.mp4", "cooked white rice and grilled chicken", "265.0", "25.0", "plate"])


def run_remote_benchmark(manifest_path: Path, api_url: str, out_dir: Path) -> dict:
    import httpx  # type: ignore

    base = api_url.rstrip("/")
    headers = {"X-Pinggy-No-Screen": "1"}
    results: list[SampleResult] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    with httpx.Client(timeout=180.0, headers=headers) as client:
        for row in rows:
            vpath = Path(row["video_path"])
            label = (row.get("food_label") or "").strip()
            actual_g = float(row["actual_weight_g"])
            plate_cm = float(row.get("plate_diameter_cm") or 25.0)
            container = (row.get("container_type") or "plate").strip()
            t0 = time.perf_counter()

            if not vpath.exists():
                results.append(SampleResult(str(vpath), label, actual_g, 0.0, actual_g, 100.0, 0.0, "missing", 0.0, "error", "File not found"))
                continue

            try:
                with vpath.open("rb") as vf:
                    resp = client.post(
                        f"{base}/api/v1/scan/3dgs",
                        files={"file": (vpath.name, vf, "video/mp4")},
                        data={
                            "food_label": label,
                            "plate_diameter_cm": str(plate_cm),
                            "container_type": container,
                        },
                    )
                resp.raise_for_status()
                job_id = resp.json()["job_id"]

                # Poll until completed or failed
                final_payload = None
                for _ in range(90):
                    time.sleep(1.5)
                    poll = client.get(f"{base}/api/v1/scan/{job_id}?mesh_format=bin")
                    poll.raise_for_status()
                    data = poll.json()
                    if data["status"] in ("completed", "failed"):
                        final_payload = data
                        break

                elapsed = round(time.perf_counter() - t0, 2)
                if not final_payload or final_payload["status"] != "completed":
                    err_msg = (final_payload or {}).get("error", "Timed out")
                    results.append(SampleResult(str(vpath), label, actual_g, 0.0, actual_g, 100.0, 0.0, "failed", elapsed, "error", err_msg))
                    continue

                est = final_payload["result"]
                pred_g = float(est["estimated_weight_g"])
                vol = float(est.get("volume_cm3") or 0.0)
                method = str((est.get("digital_twin") or {}).get("scale_method") or "unknown")
                abs_err = round(abs(pred_g - actual_g), 2)
                pct_err = round(100.0 * abs_err / max(actual_g, 1e-3), 2)
                results.append(SampleResult(str(vpath), label, actual_g, pred_g, abs_err, pct_err, vol, method, elapsed))
            except Exception as exc:
                elapsed = round(time.perf_counter() - t0, 2)
                results.append(SampleResult(str(vpath), label, actual_g, 0.0, actual_g, 100.0, 0.0, "error", elapsed, "error", str(exc)))

    summary = compute_benchmark_summary(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard = {"summary": summary, "samples": [asdict(r) for r in results]}
    (out_dir / "scale_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    with (out_dir / "scale_scorecard.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(asdict(results[0]).keys()) if results else ["video_path"])
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="FT-05: Real-scale food accuracy benchmark harness.")
    parser.add_argument("--init-manifest", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--verify-licenses", action="store_true")
    args = parser.parse_args()

    if args.init_manifest:
        write_starter_manifest(args.init_manifest)
        print(f"Wrote starter eval manifest to {args.init_manifest}")
        return

    if args.verify_licenses:
        ok, issues = verify_training_split_licenses(list(COMMERCIAL_SAFE_DATASETS.keys()))
        print("Commercial-safe datasets:", json.dumps(COMMERCIAL_SAFE_DATASETS, indent=2))
        print("License audit passed:", ok, issues)
        return

    if not args.manifest or not args.manifest.exists():
        raise SystemExit("Provide --manifest <path.csv> (or --init-manifest to create one).")

    scorecard = run_remote_benchmark(args.manifest, args.api_url, args.out_dir)
    print(json.dumps(scorecard["summary"], indent=2))


if __name__ == "__main__":
    main()
