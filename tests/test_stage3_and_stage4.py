"""Tests for Stage 3 (gsplat COLMAP data/PLY helpers) and Stage 4 (RANSAC + DBSCAN + Volume)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.pipeline_c.colmap_io import CameraPose
from app.pipeline_c.stage3_gsplat import (
    build_viewmat_4x4,
    compute_scene_radius,
    export_gaussians_ply,
    load_sparse_points_txt,
)
from app.pipeline_c.stage4_volume import estimate_volume_cm3, read_ascii_ply_points


def test_stage3_sparse_points_viewmat_and_ply_roundtrip(tmp_path: Path):
    pts_txt = tmp_path / "points3D.txt"
    pts_txt.write_text(
        "# 3D point list\n"
        "1 0.1 0.2 0.3 255 128 0 0.5 1 0\n"
        "2 0.4 0.5 0.6 0 255 128 0.5 1 1\n",
        encoding="utf-8",
    )
    xyz, rgb = load_sparse_points_txt(pts_txt)
    assert len(xyz) == 2
    assert math.isclose(rgb[0][0], 1.0, abs_tol=1e-4)
    assert compute_scene_radius(xyz) > 0.1

    pose = CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
    viewmat = build_viewmat_4x4(pose)
    assert viewmat[2][3] == 3.0
    assert viewmat[3] == [0.0, 0.0, 0.0, 1.0]

    ply_path = tmp_path / "out.ply"
    export_gaussians_ply(ply_path, xyz, rgb)
    reloaded = read_ascii_ply_points(ply_path)
    assert len(reloaded) == 2
    assert math.isclose(reloaded[1][2], 0.6, abs_tol=1e-5)


def test_stage4_recovers_rectangular_block_volume_with_table_and_outliers(tmp_path: Path):
    """6 cm x 6 cm x 4 cm food block (true volume = 144 cm^3) on a table + floating outliers."""
    cm_per_unit = 10.0
    points_cm: list[tuple[float, float, float]] = []

    # Dense table plane at z = 0 (-14..14 cm -> 841 pts, unambiguously larger than food top)
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            points_cm.append((float(ix), float(iy), 0.0))

    # Top surface of 6x6x4 cm food block (0..6 cm in x,y at height z=4 cm, 0.25 cm spacing)
    for ix in range(25):
        for iy in range(25):
            points_cm.append((ix * 0.25, iy * 0.25, 4.0))

    # Floating background outlier cluster far away (should be removed by DBSCAN)
    for k in range(5):
        points_cm.append((25.0 + k * 0.1, 25.0, 10.0))

    # Convert to arbitrary COLMAP units and export PLY + scale.json
    xyz_colmap = [[x / cm_per_unit, y / cm_per_unit, z / cm_per_unit] for x, y, z in points_cm]
    rgb = [[0.8, 0.2, 0.2] for _ in xyz_colmap]

    ply_path = tmp_path / "block.ply"
    export_gaussians_ply(ply_path, xyz_colmap, rgb)
    scale_json = tmp_path / "scale.json"
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": cm_per_unit}), encoding="utf-8")
    out_json = tmp_path / "volume.json"

    result = estimate_volume_cm3(ply_path, scale_json, out_json, voxel_size_cm=0.25)
    # True volume is 144.0 cm^3; voxelization tolerance within 10%
    assert 130.0 <= result["volume_cm3"] <= 158.0
    assert result["food_point_count"] >= 600
    assert result["dimensions_cm"]["length_cm"] == 6.0
    assert result["dimensions_cm"]["width_cm"] == 6.0
    assert result["dimensions_cm"]["height_cm"] == 4.0
    assert len(result["preview_points"]) > 50
    # Solid true-color surface mesh verification (preserves red-dominant RGB [0.8, 0.2, 0.2])
    mesh = result["mesh"]
    assert len(mesh["vertices"]) > 50
    assert len(mesh["faces"]) > 80
    assert max(v[3] for v in mesh["vertices"]) >= 190  # true red channel preserved
    n_verts = len(mesh["vertices"])
    assert all(0 <= i < n_verts for tri in mesh["faces"] for i in tri)


def test_stage4_recovers_hemisphere_apple_volume(tmp_path: Path):
    """4.0 cm radius hemisphere (true volume = 2/3 * pi * 4^3 ~= 134.04 cm^3) on a plate."""
    radius = 4.0
    points_cm: list[tuple[float, float, float]] = []

    # Table plane
    for ix in range(-10, 11):
        for iy in range(-10, 11):
            points_cm.append((float(ix), float(iy), 0.0))

    # Hemisphere surface on top of table
    step = 0.25
    steps = int((2 * radius) / step) + 1
    for ix in range(steps):
        x = -radius + ix * step
        for iy in range(steps):
            y = -radius + iy * step
            r2 = x * x + y * y
            if r2 <= radius * radius:
                z = math.sqrt(max(0.0, radius * radius - r2))
                if z > 0.45:
                    points_cm.append((x, y, z))

    ply_path = tmp_path / "hemi.ply"
    export_gaussians_ply(ply_path, points_cm, [[0.9, 0.1, 0.1]] * len(points_cm))
    scale_json = tmp_path / "scale.json"
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": 1.0}), encoding="utf-8")
    out_json = tmp_path / "volume.json"

    result = estimate_volume_cm3(ply_path, scale_json, out_json, voxel_size_cm=0.4)
    true_vol = (2.0 / 3.0) * math.pi * (radius**3)  # 134.04 cm^3
    assert abs(result["volume_cm3"] - true_vol) / true_vol < 0.12


def test_stage3_knn_scales_exp_lr_sh_roundtrip_and_gaussian_ssim():
    import numpy as np
    import pytest
    torch = pytest.importorskip("torch")

    from app.pipeline_c.stage3_gsplat import (
        _ssim_loss,
        compute_exp_lr,
        compute_knn_initial_scales,
        rgb_to_sh0,
        sh0_to_rgb,
    )

    # k-NN scales: dense cluster points should get strictly smaller log-scales than an isolated outlier
    dense = np.array(
        [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.02, 0.02, 0.0]],
        dtype=np.float32,
    )
    outlier = np.array([[2.0, 2.0, 2.0]], dtype=np.float32)
    pts = np.vstack([dense, outlier])
    scales = compute_knn_initial_scales(pts, scene_radius=2.0, k=3)
    assert scales.shape == (5, 3)
    assert scales[0, 0] < scales[4, 0]

    # Small point count fallback (< 4 points)
    tiny_scales = compute_knn_initial_scales(pts[:2], scene_radius=1.0, k=3)
    assert tiny_scales.shape == (2, 3)
    assert np.all(np.isfinite(tiny_scales))

    # Exponential LR schedule decays smoothly from lr_init to lr_final
    lr_start = compute_exp_lr(0, 100, 1e-3, 1e-5)
    lr_mid = compute_exp_lr(50, 100, 1e-3, 1e-5)
    lr_end = compute_exp_lr(99, 100, 1e-3, 1e-5)
    assert math.isclose(lr_start, 1e-3, rel_tol=1e-5)
    assert math.isclose(lr_end, 1e-5, rel_tol=1e-5)
    assert lr_end < lr_mid < lr_start

    # SH0 RGB round-trip
    rgb = torch.tensor([[0.0, 0.5, 1.0], [0.25, 0.75, 0.33]], dtype=torch.float32)
    rgb_rt = sh0_to_rgb(rgb_to_sh0(rgb))
    assert torch.allclose(rgb, rgb_rt, atol=1e-5)

    # 11x11 separable Gaussian D-SSIM: ~0 for identical, >0.3 for inverted, differentiable
    img = torch.rand((1, 3, 48, 48), dtype=torch.float32, requires_grad=True)
    same_loss = _ssim_loss(img, img.detach())
    assert float(same_loss.item()) < 1e-4

    inv_loss = _ssim_loss(img, 1.0 - img.detach())
    assert float(inv_loss.item()) > 0.3
    inv_loss.backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()


def test_stage3_gsplat_v2_hybrid_warm_start_mcmc_depth_and_npz_export(tmp_path: Path, monkeypatch):
    import sys
    import types
    import numpy as np
    import pytest
    torch = pytest.importorskip("torch")
    from PIL import Image

    from app.pipeline_c import stage3_gsplat as s3

    # Build tiny synthetic COLMAP scene + 2 RGB frames + TSDF .npz warm-start seed cloud
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for name, color in (("frame_0001.jpg", (210, 180, 140)), ("frame_0002.jpg", (200, 170, 130))):
        arr = np.full((32, 32, 3), color, dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / name)

    colmap_dir = tmp_path / "colmap"
    txt_dir = colmap_dir / "sparse_txt"
    txt_dir.mkdir(parents=True)
    (txt_dir / "cameras.txt").write_text(
        "# Camera list\n1 PINHOLE 32 32 40.0 40.0 16.0 16.0\n", encoding="utf-8"
    )
    (txt_dir / "images.txt").write_text(
        "# Image list\n"
        "1 1 0 0 0 0 0 2.0 1 frame_0001.jpg\n"
        "16.0 16.0 -1\n"
        "2 1 0 0 0 0.2 0 2.0 1 frame_0002.jpg\n"
        "16.0 16.0 -1\n",
        encoding="utf-8",
    )
    (txt_dir / "points3D.txt").write_text(
        "# Sparse points\n"
        "1 0.0 0.0 0.0 100 100 100 0.5\n"
        "2 0.5 0.0 0.0 120 120 120 0.5\n",
        encoding="utf-8",
    )

    seed_npz = tmp_path / "tsdf_seed.npz"
    rng = np.random.default_rng(7)
    seed_xyz = rng.uniform(-0.3, 0.3, size=(64, 3)).astype(np.float32)
    seed_rgb = np.full((64, 3), [215, 185, 145], dtype=np.uint8)
    np.savez_compressed(str(seed_npz), xyz=seed_xyz, rgb=seed_rgb)

    # Mock aligned depth maps in COLMAP units
    monkeypatch.setattr(
        s3,
        "_prepare_aligned_colmap_depths",
        lambda *_args, **_kwargs: {
            "frame_0001.jpg": np.full((32, 32), 2.0, dtype=np.float32),
            "frame_0002.jpg": np.full((32, 32), 2.0, dtype=np.float32),
        },
    )

    for strat_name in ("mcmc", "default"):
        calls = {"render_modes": [], "pre_backward": 0, "post_backward": 0, "means_lrs": []}
        opt_keys_seen: list[list[str]] = []

        def fake_rasterization(
            *, means, quats, scales, opacities, colors, viewmats, Ks, width, height,
            sh_degree=None, render_mode="RGB", packed=True, absgrad=False,
        ):
            calls["render_modes"].append(render_mode)
            base_c = colors[:, 0, :] if colors.ndim == 3 else colors
            avg_c = (base_c.mean(dim=0) * s3.SH_C0 + 0.5) if sh_degree is not None else base_c.mean(dim=0)
            rgb_img = avg_c.view(1, 1, 1, 3).expand(1, height, width, 3)
            # Couple means, scales, quats, and opacities differentiably
            offset = (means.mean() + scales.mean() + quats.mean() + opacities.mean()) * 1e-3
            rgb_img = rgb_img + offset
            alpha = torch.ones((1, height, width, 1), dtype=torch.float32, device=means.device)
            if render_mode == "RGB+ED":
                depth = (torch.full((1, height, width, 1), 2.0, dtype=torch.float32, device=means.device) + means.mean() * 0.01)
                renders = torch.cat([rgb_img, depth], dim=-1)
            else:
                renders = rgb_img
            info = {"radii": torch.ones((1, means.shape[0], 2), dtype=torch.float32, device=means.device)}
            return renders, alpha, info

        class FakeMCMCStrategy:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def check_sanity(self, params, optimizers):
                assert "means" in params and "means" in optimizers

            def initialize_state(self):
                return {"init": True}

            def step_post_backward(self, *, params, optimizers, state, step, info, lr):
                calls["post_backward"] += 1
                calls["means_lrs"].append(lr)
                opt_keys_seen.append(sorted(optimizers.keys()))

        class FakeDefaultStrategy:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def check_sanity(self, params, optimizers):
                assert "means" in params and "means" in optimizers

            def initialize_state(self, scene_scale=1.0):
                return {"scene_scale": scene_scale}

            def step_pre_backward(self, *, params, optimizers, state, step, info):
                calls["pre_backward"] += 1

            def step_post_backward(self, *, params, optimizers, state, step, info, packed=True):
                calls["post_backward"] += 1
                calls["means_lrs"].append(optimizers["means"].param_groups[0]["lr"])
                opt_keys_seen.append(sorted(optimizers.keys()))

        fake_gsplat = types.ModuleType("gsplat")
        fake_gsplat.rasterization = fake_rasterization
        fake_strategy = types.ModuleType("gsplat.strategy")
        fake_strategy.MCMCStrategy = FakeMCMCStrategy
        fake_strategy.DefaultStrategy = FakeDefaultStrategy

        monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)
        monkeypatch.setitem(sys.modules, "gsplat.strategy", fake_strategy)

        out_npz = tmp_path / f"cloud_{strat_name}.npz"
        res_path = s3.run_gsplat_reconstruction(
            images_dir,
            colmap_dir,
            out_npz,
            iterations=12,
            max_gaussians=1000,
            sh_degree=1,
            strategy_name=strat_name,
            init_cloud_path=seed_npz,
            use_depth_supervision=True,
            device_override="cpu",
        )
        assert res_path == out_npz and out_npz.exists()
        with np.load(str(out_npz)) as saved:
            assert np.all(np.isfinite(saved["xyz"]))
            assert saved["rgb"].dtype == np.uint8
            assert saved["xyz"].shape == (64, 3)
            assert saved["scales"].shape == (64, 3)
            assert saved["quats"].shape == (64, 4)
            assert saved["opacities"].shape == (64,)
            assert saved["opacities"].dtype == np.uint8

        meta = json.loads((tmp_path / "gsplat_meta.json").read_text(encoding="utf-8"))
        assert meta["init_source"] == "tsdf_warm_start"
        assert meta["depth_supervised"] is True
        assert meta["sh_degree"] == 1
        assert meta["strategy"] == strat_name
        assert meta["stopped_step"] == 12
        assert all(m == "RGB+ED" for m in calls["render_modes"])
        assert calls["post_backward"] == 12
        if strat_name == "default":
            assert calls["pre_backward"] == 12
        assert calls["means_lrs"][-1] < calls["means_lrs"][0]
        assert all("sh0" in keys and "shN" in keys and "means" in keys for keys in opt_keys_seen)


def test_orchestrator_select_3d_engine_and_hybrid_inprocess_routing(tmp_path: Path, monkeypatch):
    import asyncio
    import numpy as np

    from app.config import settings
    from app.pipeline_c import orchestrator as orch
    from app.pipeline_c import stage2_poses, stage3_gsplat, stage4_volume, tsdf_engine

    assert orch._select_3d_engine("hybrid") == "hybrid"
    assert orch._select_3d_engine("gsplat") == "gsplat"
    assert orch._select_3d_engine("tsdf") == "tsdf"

    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "pipeline_exec_mode", "inprocess")
    monkeypatch.setattr(settings, "gemini_api_key", "")

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "frame_0001.jpg").write_bytes(b"\xff\xd8\xff\xe0fake")

    invocations: list[tuple[str, str, str | None]] = []

    def fake_poses(fdir, colmap_dir, **_kwargs):
        (colmap_dir / "sparse_txt").mkdir(parents=True, exist_ok=True)
        (colmap_dir / "scale.json").write_text(json.dumps({"cm_per_colmap_unit": 1.0, "method": "aruco_triangulation"}), encoding="utf-8")

    def fake_tsdf(_fdir, _cdir, out_npz, _scale, **_kwargs):
        invocations.append(("tsdf", Path(out_npz).name, None))
        np.savez_compressed(str(out_npz), xyz=np.zeros((10, 3), dtype=np.float32), rgb=np.full((10, 3), 200, dtype=np.uint8))
        return out_npz

    def fake_gsplat(_fdir, _cdir, out_path, **kwargs):
        init_p = kwargs.get("init_cloud_path")
        invocations.append(("gsplat", Path(out_path).name, Path(init_p).name if init_p else None))
        np.savez_compressed(str(out_path), xyz=np.zeros((10, 3), dtype=np.float32), rgb=np.full((10, 3), 200, dtype=np.uint8))
        return out_path

    def fake_vol(_cloud, _scale, _out_json, **_kwargs):
        return {
            "volume_cm3": 120.0,
            "dimensions_cm": {"length_cm": 6.0, "width_cm": 6.0, "height_cm": 4.0},
            "preview_points": [],
            "mesh": {"vertices": [], "faces": []},
        }

    monkeypatch.setattr(stage2_poses, "run_colmap_sparse", fake_poses)
    monkeypatch.setattr(tsdf_engine, "run_tsdf_reconstruction", fake_tsdf)
    monkeypatch.setattr(stage3_gsplat, "run_gsplat_reconstruction", fake_gsplat)
    monkeypatch.setattr(stage4_volume, "estimate_volume_cm3", fake_vol)
    monkeypatch.setattr(orch, "_has_tsdf_deps", lambda: True)
    monkeypatch.setattr(orch, "_run_module_subprocess", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("subprocess should not be called")))

    # Case 1: engine="hybrid" with gsplat available -> TSDF seed -> warm-start 3DGS .npz in-process
    invocations.clear()
    monkeypatch.setattr(orch, "_has_gsplat_cuda", lambda: True)
    est_hyb = asyncio.run(
        orch.run_3dgs_pipeline_job(
            "hyb01", tmp_path / "v.mp4", food_label="apple", dry_run=False, engine="hybrid", pre_extracted_frames_dir=frames_dir
        )
    )
    assert est_hyb.volume_cm3 == 120.0
    assert invocations == [("tsdf", "tsdf_seed.npz", None), ("gsplat", "cloud.npz", "tsdf_seed.npz")]

    # Case 2: engine="hybrid" without gsplat -> gracefully falls back to TSDF cloud
    invocations.clear()
    monkeypatch.setattr(orch, "_has_gsplat_cuda", lambda: False)
    est_fb = asyncio.run(
        orch.run_3dgs_pipeline_job(
            "hyb02", tmp_path / "v.mp4", food_label="apple", dry_run=False, engine="hybrid", pre_extracted_frames_dir=frames_dir
        )
    )
    assert "3D engine: tsdf" in (est_fb.notes or "")
    assert invocations == [("tsdf", "tsdf_seed.npz", None)]

    # Case 3: engine="gsplat" runs in-process with .npz output & TSDF warm-start (no splat.ply subprocess!)
    invocations.clear()
    monkeypatch.setattr(settings, "gsplat_warm_start_tsdf", True)
    est_gs = asyncio.run(
        orch.run_3dgs_pipeline_job(
            "gs01", tmp_path / "v.mp4", food_label="apple", dry_run=False, engine="gsplat", pre_extracted_frames_dir=frames_dir
        )
    )
    assert est_gs.volume_cm3 == 120.0
    assert invocations == [("tsdf", "tsdf_seed.npz", None), ("gsplat", "cloud.npz", "tsdf_seed.npz")]


def test_orient_plane_toward_cameras_prevents_upside_down_flip(tmp_path: Path):
    from app.pipeline_c.stage4_volume import _orient_plane_toward_cameras

    colmap_dir = tmp_path / "colmap"
    txt_dir = colmap_dir / "sparse_txt"
    txt_dir.mkdir(parents=True)
    # Camera at world C = (0, 0, -5) when R=I and t=(0, 0, 5)
    (txt_dir / "images.txt").write_text(
        "# Image list\n"
        "1 1 0 0 0 0 0 5.0 1 frame_0001.jpg\n"
        "16.0 16.0 -1\n"
        "2 1 0 0 0 0.2 0 5.0 1 frame_0002.jpg\n"
        "16.0 16.0 -1\n",
        encoding="utf-8",
    )
    # Plane z = 0 with normal pointing AWAY from camera (+z).
    # At C = (0, 0, -5), 0*x + 0*y + 1*z + 0 = -5 < 0 -> must flip to (0, 0, -1, 0).
    flipped = _orient_plane_toward_cameras(0.0, 0.0, 1.0, 0.0, colmap_dir, cm_per_unit=10.0)
    assert flipped == (0.0, 0.0, -1.0, -0.0)

    # Normal already pointing toward camera (-z) stays unchanged.
    kept = _orient_plane_toward_cameras(0.0, 0.0, -1.0, 0.0, colmap_dir, cm_per_unit=10.0)
    assert kept == (0.0, 0.0, -1.0, 0.0)


def test_job_store_preserves_points_when_mesh_has_no_faces():
    from datetime import datetime, timezone
    from app.schemas import (
        DigitalTwinPreview,
        DimensionsCm,
        JobStatus,
        MacroBreakdown,
        NutritionEstimate,
        PipelineStage,
        ScanJob,
        ScanMode,
        TwinMesh,
    )
    from app.services.job_store import _compact_job_for_storage, _inflate_job_for_format

    pts = [[0.0, 0.0, 0.0, 230, 220, 200], [1.0, 0.5, 0.2, 235, 225, 205]]
    twin = DigitalTwinPreview(
        volume_cm3=100.0,
        estimated_weight_g=85.0,
        density_g_per_cm3=0.85,
        scale_calibrated=True,
        scale_method="plate_box_anchor",
        dimensions_cm=DimensionsCm(length_cm=10.0, width_cm=8.0, height_cm=3.0),
        point_count=len(pts),
        points=pts,
        mesh=TwinMesh(vertices=pts, faces=[]),
    )
    job = ScanJob(
        job_id="pts-only-1",
        trace_id="trace-1",
        mode=ScanMode.THREE_DGS,
        status=JobStatus.COMPLETED,
        stage=PipelineStage.DONE,
        progress_pct=100,
        dry_run=False,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        result=NutritionEstimate(
            food_label="Cooked White Rice",
            confidence=0.9,
            volume_cm3=100.0,
            density_g_per_cm3=0.85,
            estimated_weight_g=85.0,
            macros=MacroBreakdown(calories_kcal=110.0, protein_g=2.0, carbs_g=24.0, fat_g=0.2, fiber_g=0.3),
            source="test",
            digital_twin=twin,
        ),
    )

    compacted = _compact_job_for_storage(job)
    assert compacted.result is not None and compacted.result.digital_twin is not None
    assert compacted.result.digital_twin.mesh_bin is None
    assert compacted.result.digital_twin.points == pts

    served_bin = _inflate_job_for_format(job, mesh_format="bin")
    assert served_bin.result is not None and served_bin.result.digital_twin is not None
    assert served_bin.result.digital_twin.mesh_bin is None
    assert served_bin.result.digital_twin.points == pts


def test_fit_robust_affine_depth_rejects_outliers_and_handles_small_inputs():
    from app.pipeline_c.tsdf_engine import _fit_robust_affine_depth

    # True relation: z = 0.25 * d + 0.30, with 20% gross outliers
    d_in = [0.4 + 0.1 * i for i in range(16)]
    z_in = [0.25 * d + 0.30 for d in d_in]
    d_out = [0.5, 0.9, 1.3, 1.7]
    z_out = [2.5, 0.05, 3.0, 0.1]

    a, b = _fit_robust_affine_depth(d_in + d_out, z_in + z_out)
    assert abs(a - 0.25) < 0.02
    assert abs(b - 0.30) < 0.02

    # Small input (< 12) falls back to scale-only (b == 0.0)
    sa, sb = _fit_robust_affine_depth([1.0, 2.0, 3.0], [0.5, 1.0, 1.5])
    assert abs(sa - 0.5) < 1e-4
    assert sb == 0.0

    # Constant depth falls back cleanly without division by zero
    ca, cb = _fit_robust_affine_depth([1.0] * 15, [0.8] * 15)
    assert abs(ca - 0.8) < 1e-4
    assert cb == 0.0


def test_splat_bin_codec_roundtrip():
    import numpy as np
    from app.services.mesh_codec import decode_twin_splat_bin, encode_twin_splat_bin

    rng = np.random.default_rng(123)
    n = 48
    xyz = rng.uniform(-5.0, 5.0, size=(n, 3)).astype(np.float32)
    scales = rng.uniform(0.05, 1.2, size=(n, 3)).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rgba = rng.integers(20, 255, size=(n, 4), dtype=np.uint8)

    b64 = encode_twin_splat_bin(xyz, scales, q, rgba)
    dec = decode_twin_splat_bin(b64)
    assert dec["count"] == n
    assert np.max(np.abs(dec["xyz"] - xyz)) < 0.01
    assert np.max(np.abs(dec["scales"] - scales)) < 0.05
    # Quaternion sign invariance: |dot(q1, q2)| ~= 1.0
    dots = np.abs(np.sum(dec["quats"] * q, axis=1))
    assert float(dots.min()) > 0.995
    assert np.array_equal(dec["rgba"], rgba)

    # Empty splat guard
    empty_dec = decode_twin_splat_bin(
        encode_twin_splat_bin(
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 4), dtype=np.uint8),
        )
    )
    assert empty_dec["count"] == 0


def test_extract_food_splats_in_plate_frame_preserves_covariance(tmp_path: Path):
    import numpy as np
    from app.pipeline_c.stage4_volume import (
        _quat_wxyz_to_rotmat,
        extract_food_splats_in_plate_frame,
    )

    # Non-axis-aligned unit plane normal
    n_vec = np.array([0.2, 0.9, -0.38729833], dtype=np.float64)
    n_vec /= np.linalg.norm(n_vec)
    d = 1.5
    plane = (float(n_vec[0]), float(n_vec[1]), float(n_vec[2]), d)

    # Build orthonormal plate basis identical to stage4_volume
    nx, ny, nz = n_vec
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    u = np.cross(n_vec, np.array(ref))
    u /= np.linalg.norm(u)
    v = np.cross(n_vec, u)
    M = np.stack([u, n_vec, v], axis=0)  # det = -1

    rng = np.random.default_rng(7)
    n_food = 32
    food_pts_arr = rng.uniform(-2.0, 2.0, size=(n_food, 3))
    # Shift food_pts onto positive side of plane
    for i in range(n_food):
        h = float(np.dot(food_pts_arr[i], n_vec) + d)
        if h < 0.5:
            food_pts_arr[i] += n_vec * (1.0 - h)
    food_pts = [tuple(p.tolist()) for p in food_pts_arr]

    scales = np.tile(np.array([[0.45, 0.12, 0.25]], dtype=np.float32), (n_food, 1))
    quats = rng.normal(size=(n_food, 4)).astype(np.float64)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rgb = np.full((n_food, 3), 230, dtype=np.uint8)
    opacities = np.full((n_food,), 220, dtype=np.uint8)

    npz_path = tmp_path / "cloud.npz"
    np.savez_compressed(
        str(npz_path),
        xyz=food_pts_arr.astype(np.float32),
        rgb=rgb,
        scales=scales.astype(np.float32),
        quats=quats.astype(np.float32),
        opacities=opacities,
    )

    out = extract_food_splats_in_plate_frame(npz_path, cm_per_unit=1.0, plane=plane, food_pts=food_pts)
    assert out is not None and out["count"] == n_food

    # Verify Sigma_twin == M @ Sigma_world @ M.T for every single Gaussian
    R_w = _quat_wxyz_to_rotmat(quats)
    R_t = _quat_wxyz_to_rotmat(out["quats"].astype(np.float64))
    S2 = np.diag(np.array([0.45, 0.12, 0.25], dtype=np.float64) ** 2)
    for i in range(n_food):
        cov_expected = M @ (R_w[i] @ S2 @ R_w[i].T) @ M.T
        cov_actual = R_t[i] @ S2 @ R_t[i].T
        assert float(np.max(np.abs(cov_expected - cov_actual))) < 1e-4


def test_extract_food_splats_filters_needle_spikes_and_sky_floaters(tmp_path: Path):
    import numpy as np
    from app.pipeline_c.stage4_volume import extract_food_splats_in_plate_frame

    plane = (0.0, 1.0, 0.0, 0.0)
    rng = np.random.default_rng(42)
    n_clean = 24
    clean_xyz = np.column_stack([
        rng.uniform(-2.0, 2.0, size=n_clean),
        rng.uniform(0.3, 1.8, size=n_clean),
        rng.uniform(-2.0, 2.0, size=n_clean),
    ]).astype(np.float32)
    food_pts = [tuple(p.tolist()) for p in clean_xyz]

    # Add 4 needle shards near food + 4 sky floaters well above food_h_max
    needle_xyz = np.array([
        [0.0, 1.0, 0.0],
        [0.2, 0.9, 0.1],
        [-0.3, 1.1, 0.2],
        [0.1, 0.8, -0.2],
    ], dtype=np.float32)
    sky_xyz = np.array([
        [0.0, 3.8, 0.0],
        [0.3, 4.2, 0.1],
        [-0.2, 3.5, -0.1],
        [0.1, 5.0, 0.2],
    ], dtype=np.float32)

    all_xyz = np.vstack([clean_xyz, needle_xyz, sky_xyz])
    all_scales = np.vstack([
        np.tile(np.array([[0.25, 0.15, 0.20]], dtype=np.float32), (n_clean, 1)),
        np.tile(np.array([[2.0, 0.03, 0.03]], dtype=np.float32), (len(needle_xyz), 1)),
        np.tile(np.array([[0.25, 0.15, 0.20]], dtype=np.float32), (len(sky_xyz), 1)),
    ])
    all_quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(all_xyz), 1))
    all_rgb = np.full((len(all_xyz), 3), 235, dtype=np.uint8)
    all_opa = np.full((len(all_xyz),), 220, dtype=np.uint8)

    npz_path = tmp_path / "noisy_cloud.npz"
    np.savez_compressed(
        str(npz_path),
        xyz=all_xyz,
        rgb=all_rgb,
        scales=all_scales,
        quats=all_quats,
        opacities=all_opa,
    )

    out = extract_food_splats_in_plate_frame(npz_path, cm_per_unit=1.0, plane=plane, food_pts=food_pts)
    assert out is not None
    assert out["count"] == n_clean
    assert float(out["scales"].max()) <= 0.55
    ratios = out["scales"].max(axis=1) / np.maximum(out["scales"].min(axis=1), 1e-4)
    assert float(ratios.max()) <= 4.0 + 1e-4


def test_apply_plate_food_mutual_exclusion_strips_utensil_and_rim():
    import numpy as np
    from app.pipeline_c.food_mask import apply_plate_food_mutual_exclusion

    h, w = 100, 100
    yy, xx = np.mgrid[0:h, 0:w]
    plate = ((xx - 50) ** 2 + (yy - 50) ** 2) <= 40 ** 2
    food = ((xx - 50) ** 2 + (yy - 50) ** 2) <= 18 ** 2
    food[48:52, 85:90] = True  # plate-rim leak
    utensil = np.zeros((h, w), dtype=bool)
    utensil[45:55, 60:72] = True  # spoon overlap

    clean_food, clean_plate = apply_plate_food_mutual_exclusion(
        food, plate_mask=plate, utensil_mask=utensil
    )

    assert clean_food[50, 50]
    assert not clean_food[50, 88]
    assert not clean_food[50, 65]
    assert clean_plate[50, 80]
    assert not clean_plate[50, 50]
    assert not clean_plate[50, 65]


def test_fit_local_plate_ring_plane_uses_explicit_plate_mask(tmp_path: Path):
    import numpy as np
    from app.pipeline_c.stage4_volume import _fit_local_plate_ring_plane

    sparse_txt = tmp_path / "sparse_txt"
    sparse_txt.mkdir(parents=True)
    # Pinhole camera looking along +Z from origin
    (sparse_txt / "cameras.txt").write_text("1 PINHOLE 100 100 100.0 100.0 50.0 50.0\n", encoding="utf-8")
    (sparse_txt / "images.txt").write_text("1 1 0 0 0 0 0 0 1 frame_0001.jpg\n\n", encoding="utf-8")

    # Exposed plate lies at z = 30 cm; bogus tilted clutter lies outside plate_mask
    rng = np.random.default_rng(7)
    plate_xy = rng.uniform(-10.0, 10.0, size=(200, 2))
    plate_pts = np.column_stack([plate_xy, np.full(200, 30.0)])
    clutter_xy = rng.uniform(15.0, 25.0, size=(120, 2))
    clutter_pts = np.column_stack([clutter_xy, 10.0 + 0.8 * clutter_xy[:, 0]])
    clean_pts = np.vstack([plate_pts, clutter_pts])

    # Explicit plate mask covers center 20..80 pixels where z=30 plate projects
    plate_mask = np.zeros((100, 100), dtype=bool)
    plate_mask[15:85, 15:85] = True

    plane = _fit_local_plate_ring_plane(
        clean_pts,
        colmap_dir=tmp_path,
        cm_per_unit=1.0,
        food_box_2d=None,
        plate_mask_2d=plate_mask,
        ref_image_name="frame_0001.jpg",
    )
    assert plane is not None
    a, b, c, d = plane
    # Camera is at z=0, plate at z=30 -> normal points toward camera (0, 0, -1), d ~= +30
    assert abs(a) < 0.05 and abs(b) < 0.05
    assert c < -0.95
    assert abs(d - 30.0) < 0.5


def test_compute_food_centered_tsdf_roi_achieves_1mm_voxels_and_5mm_trunc():
    import numpy as np
    from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose
    from app.pipeline_c.tsdf_engine import compute_food_centered_tsdf_roi

    cam = CameraIntrinsics(1, "PINHOLE", 640, 480, 500.0, 500.0, 320.0, 240.0)
    pose = CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    rng = np.random.default_rng(11)
    # 12 cm rice clump at z=0.40 m plus wide 1.5 m room background points
    food_pts = np.column_stack([
        rng.uniform(-0.06, 0.06, size=80),
        rng.uniform(-0.05, 0.05, size=80),
        rng.uniform(0.38, 0.42, size=80),
    ])
    bg_pts = np.column_stack([
        rng.uniform(-0.8, 0.8, size=200),
        rng.uniform(-0.6, 0.6, size=200),
        rng.uniform(0.6, 1.2, size=200),
    ])
    sparse_m = np.vstack([food_pts, bg_pts])

    center_m, box_len, eff_voxel_m, eff_sdf_trunc_m = compute_food_centered_tsdf_roi(
        sparse_m,
        {1: cam},
        {"frame_0001.jpg": pose},
        ["frame_0001.jpg"],
        z_med_m=0.40,
        m_per_unit=1.0,
        food_box_2d=[350.0, 350.0, 650.0, 650.0],
        ref_image_name="frame_0001.jpg",
        resolution=256,
    )
    assert 0.45 <= box_len <= 0.70
    assert eff_voxel_m <= 0.0028  # ~1.8-2.7 mm voxels (merges monocular jitter cleanly)
    assert 0.024 <= eff_sdf_trunc_m <= 0.030  # 25 mm truncation prevents multi-layer spikes
    assert abs(float(center_m[2]) - 0.40) < 0.05


def test_true_3d_tsdf_mesh_preserves_two_separated_clumps_and_exact_watertight_volume(tmp_path: Path):
    import numpy as np
    import trimesh
    from app.pipeline_c.stage4_volume import build_true_3d_food_mesh_and_volume

    # Build two separated 3D open-bottom domes (two rice mounds) on z=0 separated by a 2 cm gap
    box_a = trimesh.creation.box(extents=[4.0, 4.0, 3.0])
    box_a.apply_translation([-3.0, 0.0, 1.5])
    # Drop the bottom face (z=0) so it mimics an open top-view TSDF shell
    keep_a = box_a.triangles_center[:, 2] > 0.05
    mesh_a = trimesh.Trimesh(vertices=box_a.vertices, faces=box_a.faces[keep_a], process=True)

    box_b = trimesh.creation.box(extents=[4.0, 4.0, 2.0])
    box_b.apply_translation([3.0, 0.0, 1.0])
    keep_b = box_b.triangles_center[:, 2] > 0.05
    mesh_b = trimesh.Trimesh(vertices=box_b.vertices, faces=box_b.faces[keep_b], process=True)

    combined = trimesh.util.concatenate([mesh_a, mesh_b])
    m_xyz = np.asarray(combined.vertices, dtype=np.float64)
    m_faces = np.asarray(combined.faces, dtype=np.int32)
    m_rgb = np.full((len(m_xyz), 3), (242, 238, 228), dtype=np.uint8)
    food_pts = [tuple(p.tolist()) for p in m_xyz]
    plane = (0.0, 0.0, 1.0, 0.0)

    res = build_true_3d_food_mesh_and_volume(m_xyz, m_rgb, m_faces, plane, food_pts)
    assert res is not None
    out_mesh, wt_vol_cm3, is_wt = res
    assert is_wt is True
    # True combined volume = (4*4*3) + (4*4*2) = 48 + 32 = 80.0 cm^3
    assert wt_vol_cm3 is not None and 76.0 <= wt_vol_cm3 <= 84.0
    # Verify the two clumps remain strictly separated (2 connected mesh components!)
    out_v = np.asarray([[v[0], v[1], v[2]] for v in out_mesh["vertices"]], dtype=np.float64)
    out_f = np.asarray(out_mesh["faces"], dtype=np.int32)
    out_tm = trimesh.Trimesh(vertices=out_v, faces=out_f, process=True)
    comps = out_tm.split(only_watertight=False)
    assert len(comps) == 2


def test_bake_multiview_uv_texture_atlas_projects_real_camera_rgb_under_budget(tmp_path: Path):
    import base64
    import io
    import numpy as np
    from PIL import Image
    from app.pipeline_c.stage4_volume import bake_multiview_uv_texture_atlas

    images_dir = tmp_path / "frames"
    colmap_dir = tmp_path / "colmap"
    sparse_txt = colmap_dir / "sparse_txt"
    images_dir.mkdir(parents=True)
    sparse_txt.mkdir(parents=True)

    # Synthetic golden-brown grilled food frame (200x200)
    img_np = np.full((200, 200, 3), (185, 115, 55), dtype=np.uint8)
    img_np[70:130, 70:130] = (240, 232, 210)  # bright rice patch in center
    Image.fromarray(img_np, mode="RGB").save(images_dir / "frame_0001.jpg", quality=95)
    Image.fromarray(img_np, mode="RGB").save(images_dir / "frame_0002.jpg", quality=95)

    (sparse_txt / "cameras.txt").write_text("1 PINHOLE 200 200 200.0 200.0 100.0 100.0\n", encoding="utf-8")
    (sparse_txt / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 frame_0001.jpg\n\n"
        "2 1 0 0 0 0 0 0 1 frame_0002.jpg\n\n",
        encoding="utf-8",
    )

    # Flat food mesh at z=30 cm in world coords (plate plane normal = (0, 0, -1), d = 30)
    plane = (0.0, 0.0, -1.0, 30.0)
    food_pts = [(-3.0, -3.0, 28.0), (3.0, -3.0, 28.0), (3.0, 3.0, 28.0), (-3.0, 3.0, 28.0)]
    mesh = {
        "vertices": [
            [-3.0, 1.0, -3.0, 200, 200, 200],
            [3.0, 1.0, -3.0, 200, 200, 200],
            [3.0, 1.0, 3.0, 200, 200, 200],
            [-3.0, 1.0, 3.0, 200, 200, 200],
        ],
        "faces": [[0, 1, 2], [0, 2, 3]],
    }

    baked = bake_multiview_uv_texture_atlas(
        mesh,
        plane,
        food_pts,
        cm_per_unit=1.0,
        images_dir=images_dir,
        colmap_dir=colmap_dir,
        tex_size=512,
        max_views=2,
    )
    assert baked is not None
    data_uri, bounds = baked
    assert data_uri.startswith("data:image/")
    assert len(bounds) == 4 and bounds[2] > 5.0 and bounds[3] > 5.0
    assert len(data_uri) < 150_000  # Well under 150 KB budget

    raw_b64 = data_uri.split(",", 1)[1]
    decoded_img = Image.open(io.BytesIO(base64.b64decode(raw_b64)))
    assert decoded_img.size == (512, 512)
    center_rgb = decoded_img.getpixel((256, 256))
    assert center_rgb[0] >= 210 and center_rgb[1] >= 200 and center_rgb[2] >= 180


def test_fuse_plate_and_depth_scale_home_plate_weighting():
    from app.pipeline_c.stage2_poses import fuse_plate_and_depth_scale

    plate = {"method": "plate_box_anchor", "plate_diameter_cm": 24.5, "cm_per_colmap_unit": 10.0}
    depth = {"method": "metric_depth_ai", "cm_per_colmap_unit": 12.0}

    std = fuse_plate_and_depth_scale(plate, depth, home_plate_calibrated=False)
    home = fuse_plate_and_depth_scale(plate, depth, home_plate_calibrated=True)
    assert std is not None and home is not None
    assert home["home_plate_calibrated"] is True
    # Home-plate calibrated scale should pull significantly closer to exact plate anchor (10.0)
    assert abs(home["cm_per_colmap_unit"] - 10.0) < abs(std["cm_per_colmap_unit"] - 10.0)


def test_benchmark_scale_accuracy_summary_and_license_guard():
    from scripts.benchmark_scale_accuracy import (
        SampleResult,
        compute_benchmark_summary,
        verify_training_split_licenses,
    )

    samples = [
        SampleResult("a.mp4", "cooked white rice", 80.0, 84.0, 4.0, 5.0, 98.8, "plate_depth_fusion", 11.2),
        SampleResult("b.mp4", "grilled chicken", 150.0, 138.0, 12.0, 8.0, 145.0, "plate_depth_fusion", 13.4),
    ]
    summary = compute_benchmark_summary(samples)
    assert summary["completed_count"] == 2
    assert summary["mae_g"] == 8.0
    assert summary["mape_pct"] == 6.5
    assert summary["within_10pct_rate"] == 100.0
    assert summary["passes_10pct_gate"] is True

    ok_clean, issues_clean = verify_training_split_licenses(["nutrition5k", "foodseg103"])
    assert ok_clean is True and issues_clean == []

    ok_blocked, issues_blocked = verify_training_split_licenses(["nutrition5k", "MetaFood3D"])
    assert ok_blocked is False and len(issues_blocked) == 1


def test_true_3d_tsdf_mesh_rejects_floating_canopy_instead_of_extruding_walls():
    import numpy as np
    import trimesh
    from app.pipeline_c.stage4_volume import build_true_3d_food_mesh_and_volume

    # Open floating sheet hovering at z = 7.0 cm above plate (mimics monocular TSDF ghost canopy)
    grid = trimesh.creation.box(extents=[6.0, 6.0, 0.2])
    grid.apply_translation([0.0, 0.0, 7.0])
    top_only = grid.triangles_center[:, 2] > 7.05
    canopy = trimesh.Trimesh(vertices=grid.vertices, faces=grid.faces[top_only], process=True)

    m_xyz = np.asarray(canopy.vertices, dtype=np.float64)
    m_faces = np.asarray(canopy.faces, dtype=np.int32)
    m_rgb = np.full((len(m_xyz), 3), (235, 235, 230), dtype=np.uint8)
    food_pts = [tuple(p.tolist()) for p in m_xyz]
    plane = (0.0, 0.0, 1.0, 0.0)

    # Must return None so Stage 4 falls back cleanly to gap-filled surface mesh instead of 7 cm walls
    res = build_true_3d_food_mesh_and_volume(m_xyz, m_rgb, m_faces, plane, food_pts)
    assert res is None


def test_strip_low_plate_floor_points_removes_cool_white_plate_under_rice():
    from app.pipeline_c.stage4_volume import strip_low_plate_floor_points

    plane = (0.0, 0.0, 1.0, 0.0)
    pts: list[tuple[float, float, float]] = []
    cols: list[tuple[int, int, int]] = []

    # 80 warm cream rice points rising h = 0.8..2.2 cm
    for i in range(80):
        pts.append((float(i % 8) * 0.5, float(i // 8) * 0.5, 0.8 + (i % 5) * 0.3))
        cols.append((156, 170, 174))  # R-B = -18 (warm relative to porcelain)

    # 80 cool bluish-white glossy plate-floor bleed points at h = 0.05..0.25 cm
    for i in range(80):
        pts.append((float(i % 8) * 0.8 - 2.0, float(i // 8) * 0.8 - 2.0, 0.05 + (i % 4) * 0.05))
        cols.append((153, 172, 183))  # R-B = -30 (cool blue-white plate!)

    kept_pts, kept_cols = strip_low_plate_floor_points(pts, cols, plane)
    assert len(kept_pts) == 80
    assert all(p[2] >= 0.8 for p in kept_pts)


def test_column_volume_and_mesh_reject_floating_7cm_monocular_ghost_spikes():
    from app.pipeline_c.stage4_volume import (
        compute_dimensions_and_preview,
        compute_surface_column_volume_cm3,
    )

    plane = (0.0, 0.0, 1.0, 0.0)
    pts: list[tuple[float, float, float]] = []
    # Solid 8 cm x 8 cm x 2.0 cm rice pad (true volume = 128 cm^3)
    for ix in range(16):
        for iy in range(16):
            for layer in (1.8, 1.9, 2.0, 2.1):
                pts.append((ix * 0.5, iy * 0.5, layer))
            # Add a floating monocular ghost layer at h = 7.9 cm on 1 out of 5 samples
            pts.append((ix * 0.5, iy * 0.5, 7.9))

    vol = compute_surface_column_volume_cm3(pts, plane, voxel_size_cm=0.5)
    # Without high-spread p50 guard, vol would blow up to ~500 cm^3; with guard it stays near 128 cm^3!
    assert 105.0 <= vol <= 155.0

    dims, _preview, mesh = compute_dimensions_and_preview(pts, plane)
    ys = [v[1] for v in mesh["vertices"]]
    mesh_h = max(ys) - min(ys)
    assert mesh_h <= 3.0








