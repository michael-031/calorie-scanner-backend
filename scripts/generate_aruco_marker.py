"""Generate a printable 5.0 cm x 5.0 cm OpenCV DICT_4X4_50 ArUco scale card (300 DPI).

Run on Google Colab Pro (or any environment with opencv-contrib-python installed):
    python scripts/generate_aruco_marker.py --out assets/aruco_5cm_scale_card.png --size-cm 5.0 --marker-id 0
"""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_aruco_card(out_path: Path, size_cm: float = 5.0, marker_id: int = 0, dpi: int = 300) -> Path:
    import cv2  # type: ignore
    import numpy as np

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = max(120, int(round((size_cm / 2.54) * dpi)))
    margin_px = int(round(marker_px * 0.2))

    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
    canvas_h = marker_px + 2 * margin_px + 60
    canvas_w = marker_px + 2 * margin_px
    canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    canvas[margin_px : margin_px + marker_px, margin_px : margin_px + marker_px] = marker

    label = f"ArUco 4x4_50 ID={marker_id} | {size_cm:.1f} cm x {size_cm:.1f} cm ({dpi} DPI)"
    cv2.putText(
        canvas,
        label,
        (margin_px, margin_px + marker_px + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0,),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 300-DPI printable ArUco scale card.")
    parser.add_argument("--out", type=Path, default=Path("assets/aruco_5cm_scale_card.png"))
    parser.add_argument("--size-cm", type=float, default=5.0)
    parser.add_argument("--marker-id", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    saved = generate_aruco_card(args.out, size_cm=args.size_cm, marker_id=args.marker_id, dpi=args.dpi)
    print(f"Saved printable {args.size_cm:.1f} cm ArUco card to {saved}")


if __name__ == "__main__":
    main()
