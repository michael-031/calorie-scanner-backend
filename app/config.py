from pathlib import Path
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

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    runs_dir: Path = base_dir / "runs"
    db_path: Path = base_dir / "data" / "calscan.db"

    # Pipeline C hardware limits
    max_frames: int = 30
    max_frame_height: int = 720
    gsplat_iterations: int = 2500
    max_gaussians: int = 200_000
    colmap_max_features: int = 2048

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
