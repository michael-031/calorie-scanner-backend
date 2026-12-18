"""Real FFmpeg integration tests for Pipeline C Stage 1 (720p max, 30 frames)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.pipeline_c.stage1_frames import extract_frames


def _create_synthetic_1080p_video(video_path: Path, duration_s: int = 3) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg not installed on PATH")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_s}:size=1920x1080:rate=15",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_stage1_extracts_30_downscaled_720p_frames(tmp_path: Path):
    video = tmp_path / "sample_orbit_1080p.mp4"
    out_dir = tmp_path / "frames"
    _create_synthetic_1080p_video(video, duration_s=3)

    summary = extract_frames(video, out_dir, max_frames=30, max_height=720)

    assert summary.frame_count == 30
    assert summary.height == 720
    assert summary.width == 1280
    assert len(list(out_dir.glob("frame_*.jpg"))) == 30

    meta = json.loads((out_dir / "frames_meta.json").read_text(encoding="utf-8"))
    assert meta["frame_count"] == 30
    assert meta["height"] == 720


def test_stage1_raises_when_video_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "missing.mp4", tmp_path / "frames")
