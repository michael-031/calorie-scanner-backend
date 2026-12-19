"""Stage 1: Extract up to N downscaled (720p max) frames from a 3-5s orbit video using FFmpeg.

Can be invoked standalone as a subprocess to guarantee zero lingering RAM:
    python -m app.pipeline_c.stage1_frames --video input.mp4 --out-dir frames/ --max-frames 30 --max-height 720
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameExtractionSummary:
    frame_count: int
    width: int
    height: int
    source_duration_s: float
    out_dir: str


def _probe_duration_seconds(video_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 4.0
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return max(float(res.stdout.strip()), 0.5)
    except ValueError:
        return 4.0


def _probe_image_dimensions(image_path: Path) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return (0, 0)
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
        str(image_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    parts = res.stdout.strip().split("x")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return (0, 0)


def select_sharp_keyframes(frame_paths: list[Path], target_count: int = 30) -> list[Path]:
    """Select the sharpest frame (highest Laplacian variance) within each temporal bucket.

    Gracefully returns `frame_paths[:target_count]` if OpenCV is not installed.
    """
    if len(frame_paths) <= target_count or target_count <= 0:
        return frame_paths
    try:
        import cv2  # type: ignore
    except ImportError:
        return frame_paths[:target_count]

    bucket_size = len(frame_paths) / float(target_count)
    selected: list[Path] = []
    for i in range(target_count):
        lo = int(round(i * bucket_size))
        hi = max(lo + 1, int(round((i + 1) * bucket_size)))
        candidates = frame_paths[lo:hi]
        best_path = candidates[0]
        best_score = -1.0
        for p in candidates:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_path = p
        selected.append(best_path)
    return selected


def extract_frames(
    video_path: Path,
    out_dir: Path,
    max_frames: int = 30,
    max_height: int = 720,
) -> FrameExtractionSummary:
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found on PATH. Install FFmpeg before running Stage 1.")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale frames if re-running in the same folder
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()

    duration = _probe_duration_seconds(video_path)
    # Oversample slightly (1.5x) when OpenCV is available so blur filter can pick the sharpest frames
    oversample = 1.5
    try:
        import cv2  # type: ignore  # noqa: F401
        raw_cap = max(max_frames, int(round(max_frames * oversample)))
    except ImportError:
        raw_cap = max_frames
    target_fps = max(raw_cap / duration, 1.0)

    # Cap height to max_height while preserving aspect ratio & even width
    vf = f"fps={target_fps:.3f},scale=-2:'min({max_height},ih)'"
    output_pattern = str(out_dir / "frame_%04d.jpg")

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-frames:v",
        str(raw_cap),
        "-q:v",
        "3",
        output_pattern,
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg frame extraction failed: {proc.stderr[-400:]}")

    frames = sorted(out_dir.glob("frame_*.jpg"))
    if len(frames) > max_frames:
        keep_set = set(select_sharp_keyframes(frames, target_count=max_frames))
        for p in frames:
            if p not in keep_set:
                try:
                    p.unlink()
                except OSError:
                    pass
        frames = sorted(out_dir.glob("frame_*.jpg"))
        # Renumber sequentially so sequential matchers see contiguous indices
        temp_paths: list[Path] = []
        for idx, p in enumerate(frames, start=1):
            tmp = out_dir / f"_tmp_{idx:04d}.jpg"
            p.rename(tmp)
            temp_paths.append(tmp)
        frames = []
        for idx, tmp in enumerate(temp_paths, start=1):
            dst = out_dir / f"frame_{idx:04d}.jpg"
            tmp.rename(dst)
            frames.append(dst)

    if len(frames) < 8:
        raise RuntimeError(f"Expected at least 8 frames for 3D reconstruction, got {len(frames)}.")

    width, height = _probe_image_dimensions(frames[0])
    summary = FrameExtractionSummary(
        frame_count=len(frames),
        width=width,
        height=height,
        source_duration_s=round(duration, 2),
        out_dir=str(out_dir),
    )
    (out_dir / "frames_meta.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: FFmpeg frame extraction (720p cap).")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--max-height", type=int, default=720)
    args = parser.parse_args()

    summary = extract_frames(args.video, args.out_dir, args.max_frames, args.max_height)
    print(f"[Stage 1] Extracted {summary.frame_count} frames ({summary.width}x{summary.height}) to {summary.out_dir}")


if __name__ == "__main__":
    main()
