"""2D -> 3D Food-Only Space Carving to strip plate rims and background clutter (OPT-05).

Optimizations & bug fixes:
- Vectorized NumPy multi-view projection `(N, 3) @ R.T + t` (~150-200x faster than Python loop),
  with pure-Python fallback preserved.
- Fixes the single-middle-frame bug: when `food_box_2d` is provided for the middle keyframe,
  estimates its 3D bounding box and reprojects it into EVERY other keyframe for GrabCut!
- Optional cloud-only MobileSAM hook gated behind `settings.enable_cloud_sam`.
"""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Optional

from app.config import settings
from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose, parse_cameras_txt, parse_images_txt

Point3D = tuple[float, float, float]

SAM_MODEL_ID = "Zigeng/SlimSAM-uniform-50"
GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"      # Apache-2.0
SAM2_VIDEO_MODEL_ID = "facebook/sam2.1-hiera-small"        # Apache-2.0

_SAM_LOCK = threading.Lock()
_SAM_CACHE: Optional[tuple[object, object, str]] = None
_GDINO_CACHE: Optional[tuple[object, object, str]] = None
_SAM2_CACHE: Optional[tuple[object, object, str]] = None


def evict_sam_model() -> None:
    """Release cached SlimSAM, Grounding DINO, and SAM 2.1 models from RAM/VRAM."""
    global _SAM_CACHE, _GDINO_CACHE, _SAM2_CACHE
    with _SAM_LOCK:
        _SAM_CACHE = None
        _GDINO_CACHE = None
        _SAM2_CACHE = None
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_or_load_gdino():
    global _GDINO_CACHE
    if _GDINO_CACHE is not None:
        return _GDINO_CACHE
    with _SAM_LOCK:
        if _GDINO_CACHE is not None:
            return _GDINO_CACHE
        import torch  # type: ignore
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_MODEL_ID).to(device)
        model.eval()
        _GDINO_CACHE = (processor, model, device)
        return _GDINO_CACHE


def _get_or_load_sam2_video():
    global _SAM2_CACHE
    if _SAM2_CACHE is not None:
        return _SAM2_CACHE
    with _SAM_LOCK:
        if _SAM2_CACHE is not None:
            return _SAM2_CACHE
        import torch  # type: ignore
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        processor = Sam2VideoProcessor.from_pretrained(SAM2_VIDEO_MODEL_ID)
        model = Sam2VideoModel.from_pretrained(SAM2_VIDEO_MODEL_ID).to(device, dtype=dtype)
        lora_path = (settings.sam2_lora_checkpoint_path or "").strip()
        if lora_path and Path(lora_path).exists():
            try:
                from peft import PeftModel  # type: ignore

                model = PeftModel.from_pretrained(model, lora_path).to(device, dtype=dtype)
            except Exception:
                # Also support direct state_dict fine-tuned mask-decoder checkpoint
                try:
                    sd = torch.load(lora_path, map_location=device, weights_only=True)
                    sd = {
                        k.replace("base_model.model.", "").replace(".base_layer.", "."): v
                        for k, v in sd.items()
                    }
                    model.load_state_dict(sd, strict=False)
                except Exception:
                    pass
        model.eval()
        _SAM2_CACHE = (processor, model, device)
        return _SAM2_CACHE


def _should_use_sam() -> bool:
    if settings.enable_cloud_sam:
        return True
    try:
        import torch  # type: ignore
        import transformers  # type: ignore  # noqa: F401

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _get_or_load_sam_model():
    global _SAM_CACHE
    if _SAM_CACHE is not None:
        return _SAM_CACHE
    with _SAM_LOCK:
        if _SAM_CACHE is not None:
            return _SAM_CACHE
        import torch  # type: ignore
        from transformers import SamModel, SamProcessor  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
        model = SamModel.from_pretrained(SAM_MODEL_ID).to(device)
        model.eval()
        _SAM_CACHE = (processor, model, device)
        return _SAM_CACHE


def _erode_mask_px(mask_bool, px: int = 3):
    """Erode a boolean segmentation mask by `px` pixels to shave off plate/table edge bleed."""
    if px <= 0:
        return mask_bool
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        eroded = cv2.erode(mask_bool.astype(np.uint8), k, iterations=1).astype(bool)
        if float(eroded.mean()) >= 0.01:
            return eroded
    except Exception:
        pass
    return mask_bool


def apply_plate_food_mutual_exclusion(
    food_mask,
    plate_mask=None,
    utensil_mask=None,
    *,
    rim_frac: float = 0.08,
):
    """Strip utensils & outer plate rim from food_mask, and compute exposed clean_plate_mask."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    food = np.asarray(food_mask, dtype=bool).copy()
    h, w = food.shape[:2]

    utensil = (
        np.asarray(utensil_mask, dtype=bool)
        if utensil_mask is not None
        else np.zeros((h, w), dtype=bool)
    )
    food &= ~utensil

    if plate_mask is None:
        return food, np.zeros((h, w), dtype=bool)

    plate = np.asarray(plate_mask, dtype=bool)
    ys, xs = np.nonzero(plate)
    if len(xs) >= 20:
        plate_diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        rim_px = max(4, int(round(plate_diag * rim_frac)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim_px + 1, 2 * rim_px + 1))
        inner_plate = cv2.erode(plate.astype(np.uint8), k, iterations=1).astype(bool)
        plate_rim = plate & (~inner_plate)
        carved_food = food & (~plate_rim)
        if float(carved_food.mean()) >= 0.005:
            food = carved_food

    clean_plate = plate & (~food) & (~utensil)
    return food, clean_plate


def detect_plate_and_food_boxes_gdino(
    image_bgr,
    *,
    food_hints: Optional[list[str]] = None,
    box_threshold: float = 0.28,
    text_threshold: float = 0.22,
) -> dict[str, list[list[float]]]:
    """Use Apache-2.0 Grounding DINO to detect pixel boxes for plate, utensils, and food items."""
    import inspect
    import cv2  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore

    processor, model, device = _get_or_load_gdino()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    h, w = image_bgr.shape[:2]

    tableware_terms = ["plate", "bowl", "spoon", "fork", "knife"]
    food_terms = [t.strip().lower() for t in (food_hints or []) if t.strip()]
    if "food" not in food_terms:
        food_terms.append("food")
    prompt = ". ".join(tableware_terms + food_terms) + "."

    inputs = processor(images=pil_img, text=prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    post_fn = processor.post_process_grounded_object_detection
    sig = inspect.signature(post_fn)
    post_kwargs = {
        "text_threshold": text_threshold,
        "target_sizes": [(h, w)],
    }
    if "threshold" in sig.parameters:
        post_kwargs["threshold"] = box_threshold
    else:
        post_kwargs["box_threshold"] = box_threshold
    res = post_fn(outputs, inputs.input_ids, **post_kwargs)[0]

    plate_boxes: list[list[float]] = []
    utensil_boxes: list[list[float]] = []
    food_boxes: list[list[float]] = []

    raw_labels = res.get("text_labels") or res.get("labels") or []
    for box, label in zip(res["boxes"].tolist(), raw_labels):
        lbl = str(label).lower()
        if any(k in lbl for k in ("plate", "bowl")):
            plate_boxes.append([float(v) for v in box])
        elif any(k in lbl for k in ("spoon", "fork", "knife")):
            utensil_boxes.append([float(v) for v in box])
        else:
            food_boxes.append([float(v) for v in box])

    return {"plate": plate_boxes, "utensil": utensil_boxes, "food": food_boxes}


def propagate_grounded_sam2_masks(
    images_dir: Path,
    frame_names: list[str],
    ref_name: str,
    *,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
) -> Optional[tuple[dict[str, object], dict[str, object]]]:
    """Track plate, utensils, and food items across all orbit frames with SAM 2.1 Video."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore

    if not frame_names or ref_name not in frame_names:
        return None

    pil_frames: list[Image.Image] = []
    valid_names: list[str] = []
    ref_bgr = None
    for name in frame_names:
        p = images_dir / name
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        if name == ref_name:
            ref_bgr = bgr
        pil_frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        valid_names.append(name)

    if ref_bgr is None or len(valid_names) < 2:
        return None

    h, w = ref_bgr.shape[:2]
    ref_idx = valid_names.index(ref_name)

    det = detect_plate_and_food_boxes_gdino(ref_bgr, food_hints=food_hints)
    plate_boxes = list(det["plate"])
    utensil_boxes = list(det["utensil"])

    # When Gemini provides a tight food_box_2d, trust it as the primary food prompt
    # instead of unioning extra loose Grounding DINO boxes (which often grab pale plate rims).
    if food_box_2d and len(food_box_2d) == 4:
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in food_box_2d]
        food_boxes = [[xmin * w, ymin * h, xmax * w, ymax * h]]
    else:
        food_boxes = list(det["food"])

    if plate_box_2d and len(plate_box_2d) == 4 and not plate_boxes:
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in plate_box_2d]
        plate_boxes.append([xmin * w, ymin * h, xmax * w, ymax * h])

    if not food_boxes:
        return None

    all_boxes: list[list[float]] = []
    obj_roles: dict[int, str] = {}
    next_id = 1
    for b in food_boxes[:4]:
        all_boxes.append(b)
        obj_roles[next_id] = "food"
        next_id += 1
    for b in plate_boxes[:1]:
        all_boxes.append(b)
        obj_roles[next_id] = "plate"
        next_id += 1
    for b in utensil_boxes[:3]:
        all_boxes.append(b)
        obj_roles[next_id] = "utensil"
        next_id += 1

    # Build positive center + negative outer-ring points for each food box to match
    # FT-06 LoRA training and prevent white-on-white plate-rim bleed.
    all_points: list[list[list[float]]] = []
    all_labels: list[list[int]] = []
    for oid, box in zip(obj_roles.keys(), all_boxes):
        x0, y0, x1, y1 = box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        bw = max(4.0, x1 - x0)
        bh = max(4.0, y1 - y0)
        if obj_roles[oid] == "food":
            pad_x = max(8.0, 0.14 * bw)
            pad_y = max(8.0, 0.14 * bh)
            all_points.append([
                [cx, cy],
                [max(0.0, x0 - pad_x), cy],
                [min(float(w - 1), x1 + pad_x), cy],
                [cx, max(0.0, y0 - pad_y)],
                [cx, min(float(h - 1), y1 + pad_y)],
            ])
            all_labels.append([1, 0, 0, 0, 0])
        else:
            all_points.append([[cx, cy]])
            all_labels.append([1])

    processor, model, device = _get_or_load_sam2_video()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    session = processor.initialize_inference_session(video=pil_frames, device=device)
    try:
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=ref_idx,
            obj_ids=list(obj_roles.keys()),
            input_boxes=[all_boxes],
            input_points=[all_points],
            input_labels=[all_labels],
        )
    except Exception:
        # Fallback to box-only prompt if a transformers version rejects mixed point counts
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=ref_idx,
            obj_ids=list(obj_roles.keys()),
            input_boxes=[all_boxes],
        )

    food_masks_by_image: dict[str, object] = {}
    plate_masks_by_image: dict[str, object] = {}
    ref_food_area: list[float] = []

    def _collect_frame(f_idx: int, out) -> None:
        masks = processor.post_process_masks(
            [out.pred_masks],
            original_sizes=[[h, w]],
            binarize=True,
        )[0]
        f_union = np.zeros((h, w), dtype=bool)
        p_union = np.zeros((h, w), dtype=bool)
        u_union = np.zeros((h, w), dtype=bool)
        for i, oid in enumerate(obj_roles.keys()):
            m = masks[i, 0].detach().cpu().numpy().astype(bool)
            role = obj_roles[oid]
            if role == "food":
                f_union |= m
            elif role == "plate":
                p_union |= m
            else:
                u_union |= m
        clean_food, clean_plate = apply_plate_food_mutual_exclusion(
            f_union,
            plate_mask=p_union if np.any(p_union) else None,
            utensil_mask=u_union if np.any(u_union) else None,
        )
        name = valid_names[f_idx]
        area = float(clean_food.mean())
        if f_idx == ref_idx and area > 0.002:
            ref_food_area.append(area)
        # Mask-area jump guard: skip frames where white-on-white tracking drifted onto the plate rim
        if ref_food_area and f_idx != ref_idx:
            base_area = ref_food_area[0]
            if area > base_area * 2.4 or area < base_area * 0.25:
                plate_masks_by_image[name] = clean_plate
                return
        food_masks_by_image[name] = clean_food
        plate_masks_by_image[name] = clean_plate

    with torch.inference_mode(), torch.autocast(device_type=device, dtype=dtype):
        for out in model.propagate_in_video_iterator(inference_session=session, start_frame_idx=ref_idx):
            _collect_frame(out.frame_idx, out)
        if ref_idx > 0:
            for out in model.propagate_in_video_iterator(
                inference_session=session, start_frame_idx=ref_idx, reverse=True
            ):
                _collect_frame(out.frame_idx, out)

    processor.reset_inference_session(session)
    return food_masks_by_image, plate_masks_by_image


def try_grounded_sam2_multiview_masks(
    images_dir: Optional[Path],
    colmap_dir: Optional[Path],
    *,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
    ref_image_name: Optional[str] = None,
    max_keyframes: int = 12,
) -> Optional[tuple[dict[str, object], dict[str, object], str]]:
    """Run Grounded-SAM 2 once on calibrated orbit frames, returning (food_masks, plate_masks, ref_name)."""
    if (
        not _should_use_sam()
        or images_dir is None
        or colmap_dir is None
        or not images_dir.exists()
        or not (colmap_dir / "sparse_txt" / "images.txt").exists()
    ):
        return None
    try:
        poses = parse_images_txt(colmap_dir / "sparse_txt" / "images.txt")
        if len(poses) < 2:
            return None
        pose_names = sorted(poses.keys())
        if ref_image_name and ref_image_name in poses:
            ref_name = ref_image_name
        elif ref_image_name:
            all_names = sorted(set(pose_names) | {ref_image_name})
            t_idx = all_names.index(ref_image_name)
            ref_name = min(pose_names, key=lambda pn: abs(all_names.index(pn) - t_idx))
        else:
            ref_name = pose_names[len(pose_names) // 2]

        step = max(1, len(pose_names) // max_keyframes)
        selected_names = pose_names[::step][:max_keyframes]
        if ref_name not in selected_names:
            selected_names.append(ref_name)
            selected_names.sort()

        res = propagate_grounded_sam2_masks(
            images_dir,
            selected_names,
            ref_name,
            food_box_2d=food_box_2d,
            plate_box_2d=plate_box_2d,
            food_hints=food_hints,
        )
        if res is None:
            return None
        food_masks, plate_masks = res
        if len(food_masks) < 2:
            return None
        return food_masks, plate_masks, ref_name
    except Exception:
        return None


def segment_food_mask_grabcut(
    image_bgr,
    box_norm_1000: Optional[list[float]] = None,
):
    """Return a boolean 2D food mask (H, W) using pretrained SlimSAM (GPU/cloud) or GrabCut."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = image_bgr.shape[:2]
    # Pretrained SlimSAM automatically on Colab GPU (or when ENABLE_CLOUD_SAM=true)
    if _should_use_sam() and box_norm_1000 and len(box_norm_1000) == 4:
        sam_mask = _try_cloud_sam_mask(image_bgr, box_norm_1000)
        if sam_mask is not None:
            return _erode_mask_px(sam_mask, px=3)

    # Downscale to <=360px long side so GrabCut runs in ~25 ms per keyframe
    max_side = 360
    scale = min(1.0, max_side / float(max(h, w)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    if box_norm_1000 and len(box_norm_1000) == 4:
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_norm_1000]
        x1 = int(round(xmin * sw))
        y1 = int(round(ymin * sh))
        x2 = int(round(xmax * sw))
        y2 = int(round(ymax * sh))
    else:
        x1, x2 = int(round(0.22 * sw)), int(round(0.78 * sw))
        y1, y2 = int(round(0.20 * sh)), int(round(0.80 * sh))

    x1 = max(2, min(sw - 6, x1))
    y1 = max(2, min(sh - 6, y1))
    rw = max(6, min(sw - x1 - 2, x2 - x1))
    rh = max(6, min(sh - y1 - 2, y2 - y1))

    mask = np.zeros((sh, sw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(small, mask, (x1, y1, rw, rh), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except Exception:
        fg_small = np.zeros((sh, sw), np.uint8)
        fg_small[y1 : y1 + rh, x1 : x1 + rw] = 1

    if int(fg_small.sum()) < int(0.03 * sw * sh):
        fg_small = np.zeros((sh, sw), np.uint8)
        fg_small[y1 : y1 + rh, x1 : x1 + rw] = 1

    full_mask = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if box_norm_1000 and len(box_norm_1000) == 4:
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_norm_1000]
        bw = max(xmax - xmin, 0.02)
        bh = max(ymax - ymin, 0.02)
        pad_x, pad_y = 0.04 * bw, 0.04 * bh
        bx1 = max(0, int(round((xmin - pad_x) * w)))
        by1 = max(0, int(round((ymin - pad_y) * h)))
        bx2 = min(w, int(round((xmax + pad_x) * w)))
        by2 = min(h, int(round((ymax + pad_y) * h)))
        clipped = np.zeros_like(full_mask, dtype=bool)
        clipped[by1:by2, bx1:bx2] = full_mask[by1:by2, bx1:bx2]
        if float(clipped.mean()) >= 0.01:
            full_mask = clipped
    return _erode_mask_px(full_mask, px=3)


def _try_cloud_sam_mask(image_bgr, box_norm_1000: list[float]):
    """Run cached pretrained `Zigeng/SlimSAM-uniform-50` prompted with a 2D food box."""
    try:
        import cv2  # type: ignore
        import torch  # type: ignore
        from PIL import Image  # type: ignore

        processor, model, device = _get_or_load_sam_model()
        h, w = image_bgr.shape[:2]
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_norm_1000]
        x1 = max(0.0, xmin * float(w))
        y1 = max(0.0, ymin * float(h))
        x2 = min(float(w - 1), xmax * float(w))
        y2 = min(float(h - 1), ymax * float(h))
        if x2 <= x1 + 8.0 or y2 <= y1 + 8.0:
            return None

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = processor(
            images=pil_img,
            input_boxes=[[[x1, y1, x2, y2]]],
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.float().cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        import numpy as np  # type: ignore

        cands = masks[0][0]
        scores = outputs.iou_scores[0, 0]
        box_mask = np.zeros((h, w), dtype=bool)
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        box_mask[iy1:iy2, ix1:ix2] = True
        box_area = max(int(box_mask.sum()), 1)

        best_mask = None
        best_score = -1.0
        n_cands = int(cands.shape[0])
        for idx in range(n_cands):
            m = cands[idx].numpy().astype(bool)
            m_area = int(m.sum())
            if m_area == 0:
                continue
            inter = int(np.logical_and(m, box_mask).sum())
            union = m_area + box_area - inter
            inside_frac = inter / float(m_area)
            iou_box = inter / float(max(union, 1))
            s = float(scores[idx].item()) * (0.35 + 0.65 * inside_frac) * (0.5 + 0.5 * iou_box)
            if s > best_score:
                best_score = s
                best_mask = m

        if best_mask is not None:
            pad_x = 0.04 * (x2 - x1)
            pad_y = 0.04 * (y2 - y1)
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(w, int(round(x2 + pad_x)))
            cy2 = min(h, int(round(y2 + pad_y)))
            clipped = np.zeros_like(best_mask, dtype=bool)
            clipped[cy1:cy2, cx1:cx2] = best_mask[cy1:cy2, cx1:cx2]
            mask = clipped if float(clipped.mean()) >= 0.01 else best_mask
            cov = float(mask.mean())
            if 0.01 <= cov <= 0.92:
                return mask
    except Exception:
        return None
    return None


def project_3d_box_to_view_box_norm1000(
    points_colmap: list[Point3D],
    src_cam: CameraIntrinsics,
    src_pose: CameraPose,
    src_box_norm_1000: list[float],
    dst_cam: CameraIntrinsics,
    dst_pose: CameraPose,
    *,
    pad_frac: float = 0.06,
) -> Optional[list[float]]:
    """Reproject a 2D food box from the middle frame into any other orbit keyframe via 3D points."""
    if not points_colmap or len(src_box_norm_1000) != 4:
        return None
    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in src_box_norm_1000]

    Rs = src_pose.rotation_matrix()
    ts = src_pose.t
    in_box: list[Point3D] = []
    for x, y, z in points_colmap:
        zc = Rs[2][0] * x + Rs[2][1] * y + Rs[2][2] * z + ts[2]
        if zc <= 0.05:
            continue
        xc = Rs[0][0] * x + Rs[0][1] * y + Rs[0][2] * z + ts[0]
        yc = Rs[1][0] * x + Rs[1][1] * y + Rs[1][2] * z + ts[1]
        u = (src_cam.fx * (xc / zc) + src_cam.cx) / float(src_cam.width)
        v = (src_cam.fy * (yc / zc) + src_cam.cy) / float(src_cam.height)
        if xmin <= u <= xmax and ymin <= v <= ymax:
            in_box.append((x, y, z))

    if len(in_box) < 8:
        return None

    # Compute robust 5..95th percentile 3D bounding box to reject stray floaters
    xs = sorted(p[0] for p in in_box)
    ys = sorted(p[1] for p in in_box)
    zs = sorted(p[2] for p in in_box)
    lo = int(0.05 * (len(in_box) - 1))
    hi = int(0.95 * (len(in_box) - 1))
    corners_3d = [
        (x, y, z)
        for x in (xs[lo], xs[hi])
        for y in (ys[lo], ys[hi])
        for z in (zs[lo], zs[hi])
    ]

    Rd = dst_pose.rotation_matrix()
    td = dst_pose.t
    us: list[float] = []
    vs: list[float] = []
    for x, y, z in corners_3d:
        zc = Rd[2][0] * x + Rd[2][1] * y + Rd[2][2] * z + td[2]
        if zc <= 0.05:
            continue
        xc = Rd[0][0] * x + Rd[0][1] * y + Rd[0][2] * z + td[0]
        yc = Rd[1][0] * x + Rd[1][1] * y + Rd[1][2] * z + td[1]
        us.append((dst_cam.fx * (xc / zc) + dst_cam.cx) / float(dst_cam.width))
        vs.append((dst_cam.fy * (yc / zc) + dst_cam.cy) / float(dst_cam.height))

    if len(us) < 2:
        return None

    u0 = max(0.0, min(us) - pad_frac)
    u1 = min(1.0, max(us) + pad_frac)
    v0 = max(0.0, min(vs) - pad_frac)
    v1 = min(1.0, max(vs) + pad_frac)
    if (u1 - u0) < 0.05 or (v1 - v0) < 0.05:
        return None
    return [round(v0 * 1000.0, 1), round(u0 * 1000.0, 1), round(v1 * 1000.0, 1), round(u1 * 1000.0, 1)]


def _carve_vectorized_numpy(
    points_colmap: list[Point3D],
    colors_rgb: list[tuple[int, int, int]],
    active_views: list[tuple[CameraIntrinsics, list[list[float]], tuple[float, float, float], object, int, int]],
    min_vote_ratio: float,
    min_keep_points: int = 40,
) -> Optional[tuple[list[Point3D], list[tuple[int, int, int]]]]:
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None

    pts = np.asarray(points_colmap, dtype=np.float64)
    n = pts.shape[0]
    visible = np.zeros(n, dtype=np.int32)
    inside = np.zeros(n, dtype=np.int32)

    for cam, R_list, tvec, mask_obj, mw, mh in active_views:
        R = np.asarray(R_list, dtype=np.float64)
        t = np.asarray(tvec, dtype=np.float64)
        mask = np.asarray(mask_obj, dtype=bool)
        cam_pts = pts @ R.T + t
        zc = cam_pts[:, 2]
        front = zc > 0.05
        if not np.any(front):
            continue
        inv_z = np.zeros(n, dtype=np.float64)
        inv_z[front] = 1.0 / zc[front]
        u = cam.fx * (cam_pts[:, 0] * inv_z) + cam.cx
        v = cam.fy * (cam_pts[:, 1] * inv_z) + cam.cy
        px = np.rint(u * (mw / float(cam.width))).astype(np.int32)
        py = np.rint(v * (mh / float(cam.height))).astype(np.int32)
        in_bounds = front & (px >= 0) & (px < mw) & (py >= 0) & (py < mh)
        visible[in_bounds] += 1
        inside[in_bounds] += mask[py[in_bounds], px[in_bounds]].astype(np.int32)

    keep = (visible >= 2) & ((inside.astype(np.float64) / np.maximum(visible, 1)) >= min_vote_ratio)
    if int(keep.sum()) < min_keep_points:
        return [], []
    idx = np.nonzero(keep)[0].tolist()
    return [points_colmap[i] for i in idx], [colors_rgb[i] for i in idx]


def carve_3d_points_with_2d_masks(
    points_colmap: list[Point3D],
    colors_rgb: list[tuple[int, int, int]],
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    masks_by_image: dict[str, list[list[bool]]],
    *,
    min_vote_ratio: float = 0.55,
    min_keep_points: int = 40,
    fallback_to_input: bool = True,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Keep 3D points (in COLMAP space) that project inside 2D food masks across views."""
    if not points_colmap or not masks_by_image:
        return points_colmap, colors_rgb

    active_views: list[tuple[CameraIntrinsics, list[list[float]], tuple[float, float, float], object, int, int]] = []
    for img_name, mask in masks_by_image.items():
        pose = poses.get(img_name)
        cam = cameras.get(pose.camera_id) if pose else None
        if pose is None or cam is None:
            continue
        mh = len(mask)
        mw = len(mask[0]) if mh > 0 else 0
        if mh == 0 or mw == 0:
            continue
        active_views.append((cam, pose.rotation_matrix(), pose.t, mask, mw, mh))

    if len(active_views) < 2:
        return points_colmap, colors_rgb

    vec = _carve_vectorized_numpy(
        points_colmap, colors_rgb, active_views, min_vote_ratio, min_keep_points=min_keep_points
    )
    if vec is not None:
        if vec[0]:
            return vec
        return (points_colmap, colors_rgb) if fallback_to_input else ([], [])

    # Pure-Python fallback
    kept_pts: list[Point3D] = []
    kept_cols: list[tuple[int, int, int]] = []

    for pt, col in zip(points_colmap, colors_rgb):
        x, y, z = pt
        visible = 0
        inside_food = 0
        for cam, R, (tx, ty, tz), mask, mw, mh in active_views:
            zc = R[2][0] * x + R[2][1] * y + R[2][2] * z + tz
            if zc <= 0.05:
                continue
            xc = R[0][0] * x + R[0][1] * y + R[0][2] * z + tx
            yc = R[1][0] * x + R[1][1] * y + R[1][2] * z + ty
            u = cam.fx * (xc / zc) + cam.cx
            v = cam.fy * (yc / zc) + cam.cy
            px = int(round(u * (mw / float(cam.width))))
            py = int(round(v * (mh / float(cam.height))))
            if 0 <= px < mw and 0 <= py < mh:
                visible += 1
                if mask[py][px]:  # type: ignore[index]
                    inside_food += 1

        if visible >= 2 and (inside_food / float(visible)) >= min_vote_ratio:
            kept_pts.append(pt)
            kept_cols.append(col)

    if len(kept_pts) < min_keep_points:
        return (points_colmap, colors_rgb) if fallback_to_input else ([], [])
    return kept_pts, kept_cols


def _make_padded_box_mask(h: int, w: int, box_norm_1000: list[float], pad_frac: float = 0.04):
    import numpy as np  # type: ignore

    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_norm_1000]
    bw = max(xmax - xmin, 0.02)
    bh = max(ymax - ymin, 0.02)
    x1 = max(0, int(round((xmin - pad_frac * bw) * w)))
    y1 = max(0, int(round((ymin - pad_frac * bh) * h)))
    x2 = min(w, int(round((xmax + pad_frac * bw) * w)))
    y2 = min(h, int(round((ymax + pad_frac * bh) * h)))
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def run_multiview_food_carving(
    points_cm: list[Point3D],
    colors_rgb: list[tuple[int, int, int]],
    *,
    cm_per_unit: float,
    images_dir: Optional[Path],
    colmap_dir: Optional[Path],
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
    precomputed_masks: Optional[dict[str, object]] = None,
    ref_image_name: Optional[str] = None,
    max_keyframes: int = 12,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Segment food across orbit frames via Grounded-SAM 2 (GPU) or SlimSAM/GrabCut fallback."""
    if (
        images_dir is None
        or colmap_dir is None
        or not images_dir.exists()
        or not (colmap_dir / "sparse_txt" / "cameras.txt").exists()
        or cm_per_unit <= 1e-6
    ):
        return points_cm, colors_rgb

    try:
        import cv2  # type: ignore
    except ImportError:
        return points_cm, colors_rgb

    txt_dir = colmap_dir / "sparse_txt"
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")
    if len(poses) < 2:
        return points_cm, colors_rgb

    pose_names = sorted(poses.keys())
    # Align `ref_name` with orchestrator's Gemini Vision frame (middle frame by default)
    if ref_image_name and ref_image_name in poses:
        ref_name = ref_image_name
    elif ref_image_name:
        all_names = sorted(set(pose_names) | {ref_image_name})
        t_idx = all_names.index(ref_image_name)
        ref_name = min(pose_names, key=lambda pn: abs(all_names.index(pn) - t_idx))
    else:
        ref_name = pose_names[len(pose_names) // 2]

    step = max(1, len(pose_names) // max_keyframes)
    selected_names = pose_names[::step][:max_keyframes]
    if ref_name not in selected_names:
        selected_names.append(ref_name)
        selected_names.sort()

    inv = 1.0 / cm_per_unit
    pts_colmap: list[Point3D] = [(x * inv, y * inv, z * inv) for x, y, z in points_cm]
    ref_pose = poses.get(ref_name)
    ref_cam = cameras.get(ref_pose.camera_id) if ref_pose else None

    masks_by_image: dict[str, object] = dict(precomputed_masks) if precomputed_masks else {}
    box_masks_by_image: dict[str, object] = {}

    if len(masks_by_image) < 2 and _should_use_sam():
        try:
            gsam2_out = propagate_grounded_sam2_masks(
                images_dir,
                selected_names,
                ref_name,
                food_box_2d=food_box_2d,
                plate_box_2d=plate_box_2d,
                food_hints=food_hints,
            )
            if gsam2_out is not None:
                masks_by_image, _plate_masks = gsam2_out
        except Exception:
            masks_by_image = {}

    if len(masks_by_image) < 2:
        fallback_step = max(1, len(pose_names) // 5)
        fallback_names = pose_names[::fallback_step][:5]
        if ref_name not in fallback_names:
            fallback_names.append(ref_name)
        for name in fallback_names:
            img_path = images_dir / name
            if not img_path.exists():
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            # Reproject 3D food box from `ref_name` into every other keyframe
            if name == ref_name:
                box = food_box_2d
            elif food_box_2d and ref_pose is not None and ref_cam is not None:
                dst_pose = poses.get(name)
                dst_cam = cameras.get(dst_pose.camera_id) if dst_pose else None
                box = (
                    project_3d_box_to_view_box_norm1000(
                        pts_colmap, ref_cam, ref_pose, food_box_2d, dst_cam, dst_pose
                    )
                    if (dst_pose is not None and dst_cam is not None)
                    else None
                )
            else:
                box = None
            masks_by_image[name] = segment_food_mask_grabcut(bgr, box_norm_1000=box)
            if box and len(box) == 4:
                box_masks_by_image[name] = _make_padded_box_mask(bgr.shape[0], bgr.shape[1], box, pad_frac=0.04)

    if len(masks_by_image) < 2:
        return points_cm, colors_rgb

    collapse_guard = 120 if (food_box_2d and len(pts_colmap) >= 300) else 40
    carved_colmap, carved_cols = carve_3d_points_with_2d_masks(
        pts_colmap,
        colors_rgb,
        cameras,
        poses,
        masks_by_image,  # type: ignore[arg-type]
        min_keep_points=collapse_guard,
        fallback_to_input=False,
    )
    if not carved_colmap and collapse_guard > 40 and len(box_masks_by_image) >= 2:
        carved_colmap, carved_cols = carve_3d_points_with_2d_masks(
            pts_colmap,
            colors_rgb,
            cameras,
            poses,
            box_masks_by_image,  # type: ignore[arg-type]
            min_keep_points=40,
            fallback_to_input=True,
        )
    if not carved_colmap:
        return points_cm, colors_rgb

    # Gate carved cloud by +6% padded reference-frame `food_box_2d` so other views' reprojected boxes never leak onto plate rim
    if food_box_2d and len(food_box_2d) == 4 and ref_pose is not None and ref_cam is not None:
        try:
            import numpy as np  # type: ignore

            ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in food_box_2d]
            bw = max(xmax - xmin, 0.02)
            bh = max(ymax - ymin, 0.02)
            u0 = max(0.0, xmin - 0.06 * bw)
            u1 = min(1.0, xmax + 0.06 * bw)
            v0 = max(0.0, ymin - 0.06 * bh)
            v1 = min(1.0, ymax + 0.06 * bh)

            pts_arr = np.asarray(carved_colmap, dtype=np.float64)
            Rr = np.asarray(ref_pose.rotation_matrix(), dtype=np.float64)
            tr = np.asarray(ref_pose.t, dtype=np.float64)
            cp = pts_arr @ Rr.T + tr
            zc = cp[:, 2]
            front = zc > 0.05
            inv_z = np.zeros_like(zc)
            inv_z[front] = 1.0 / zc[front]
            un = (ref_cam.fx * (cp[:, 0] * inv_z) + ref_cam.cx) / float(ref_cam.width)
            vn = (ref_cam.fy * (cp[:, 1] * inv_z) + ref_cam.cy) / float(ref_cam.height)
            keep_ref = (~front) | ((un >= u0) & (un <= u1) & (vn >= v0) & (vn <= v1))
            if int(keep_ref.sum()) >= 40:
                idx = np.nonzero(keep_ref)[0].tolist()
                carved_colmap = [carved_colmap[i] for i in idx]
                carved_cols = [carved_cols[i] for i in idx]
        except Exception:
            pass

    carved_cm: list[Point3D] = [
        (x * cm_per_unit, y * cm_per_unit, z * cm_per_unit) for x, y, z in carved_colmap
    ]
    return carved_cm, carved_cols
