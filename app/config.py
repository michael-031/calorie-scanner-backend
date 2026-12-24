from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Hardware-safe configuration for RTX 4050 (6 GB VRAM) + 8 GB RAM."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    api_auth_token: str = ""  # Optional shared/device token enforced when non-empty

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    runs_dir: Path = base_dir / "runs"
    db_path: Path = base_dir / "data" / "calscan.db"
    scratch_dir: Optional[Path] = None

    # Storage lifecycle (OPT-01)
    keep_debug_artifacts: bool = False
    save_eval_samples: bool = False
    scratch_ttl_minutes: int = 15
    max_upload_mb: int = 35

    # Cache TTLs (OPT-03 / OPT-06)
    barcode_cache_ttl_days: int = 30
    usda_cache_ttl_days: int = 30

    # Pipeline C hardware limits & engine choices
    max_frames: int = 30
    max_frame_height: int = 720
    gsplat_iterations: int = 1500  # Accelerated hybrid 3DGS default
    max_gaussians: int = 200_000
    colmap_max_features: int = 2048
    default_3d_engine: str = "auto"  # auto | tsdf | gsplat | hybrid
    gsplat_strategy: str = "default"  # mcmc | default
    gsplat_mcmc_cap: int = 60_000
    gsplat_sh_degree: int = 0
    gsplat_depth_weight: float = 0.1
    gsplat_scale_reg_weight: float = 0.05
    gsplat_opacity_reg_weight: float = 0.003
    gsplat_warm_start_tsdf: bool = True
    pipeline_exec_mode: str = "inprocess"  # inprocess | subprocess
    sfm_max_frames: int = 18
    sfm_max_features: int = 1280
    sfm_backend: str = "auto"  # auto | gpu_pycolmap | colmap
    worker_mode: str = "inline"  # inline | process
    enable_cloud_sam: bool = False
    min_free_ram_gb: float = 2.5

    # FT-04 / FT-06 / FT-07: Commercial-safe Apache-2.0 model backbones & fine-tuned checkpoints
    depth_model_backend: str = "auto"  # auto | da3_base | da3_metric_large | dav2_small
    depth_checkpoint_path: str = ""  # Optional fine-tuned close-range tabletop depth checkpoint
    sam2_lora_checkpoint_path: str = ""  # Optional fine-tuned SAM 2.1 mask decoder LoRA checkpoint
    default_home_plate_cm: float = 0.0  # Optional saved user home-plate diameter (cm) for zero-card scale

    # External APIs (Fast Mode AI + Nutrition)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    fast_mode_provider: str = "auto"  # auto | gemini | yolo
    usda_api_key: str = "DEMO_KEY"

    # Allows testing full API + React frontend before CUDA/COLMAP/gsplat are installed
    dry_run_mode: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]


settings = Settings()
settings.runs_dir.mkdir(parents=True, exist_ok=True)
