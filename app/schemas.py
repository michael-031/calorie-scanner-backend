from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ScanMode(str, Enum):
    FAST = "fast"
    THREE_DGS = "3dgs"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PipelineStage(str, Enum):
    QUEUED = "queued"
    EXTRACT_FRAMES = "extract_frames"
    COLMAP_POSES = "colmap_poses"
    TRAIN_GSPLAT = "train_gsplat"
    SEGMENT_AND_VOLUME = "segment_and_volume"
    NUTRITION_LOOKUP = "nutrition_lookup"
    DONE = "done"


class MacroBreakdown(BaseModel):
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float = 0.0


class DimensionsCm(BaseModel):
    length_cm: float
    width_cm: float
    height_cm: float


class TwinMesh(BaseModel):
    # Each vertex: [x, y, z, r, g, b] in centered cm, RGB 0..255
    vertices: list[list[float]] = Field(default_factory=list)
    # Each face: [i0, i1, i2] triangle vertex indices
    faces: list[list[int]] = Field(default_factory=list)


class DigitalTwinPreview(BaseModel):
    dimensions_cm: DimensionsCm
    volume_cm3: float
    estimated_weight_g: float
    scale_calibrated: bool = False
    scale_method: str = "uncalibrated"
    point_count: int
    # Normalized / centered [x, y, z, r, g, b] in cm for point fallback
    points: list[list[float]] = Field(default_factory=list)
    # Watertight true-color 3D surface mesh for solid Digital Twin rendering
    mesh: Optional[TwinMesh] = None
    # Opt-in zlib-quantized binary mesh (`?mesh_format=bin`)
    mesh_bin: Optional[str] = None
    # Compressed anisotropic 3DGS splats (`<8fI` header + `<3H3B4b4B` per splat, zlib+base64)
    splat_bin: Optional[str] = None
    splat_count: int = 0
    # Baked multi-view 512x512 WebP/JPEG UV texture atlas (data URI) + [min_x, min_z, span_x, span_z]
    texture_b64: Optional[str] = None
    texture_bounds: Optional[list[float]] = None


class FoodItemEstimate(BaseModel):
    food_label: str
    estimated_weight_g: float
    volume_cm3: Optional[float] = None
    density_g_per_cm3: Optional[float] = None
    macros: MacroBreakdown
    state: Optional[str] = None
    container_type: Optional[str] = None
    source: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class NutritionEstimate(BaseModel):
    food_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    volume_cm3: Optional[float] = None
    dimensions_cm: Optional[DimensionsCm] = None
    density_g_per_cm3: Optional[float] = None
    estimated_weight_g: float
    macros: MacroBreakdown
    source: str
    notes: Optional[str] = None
    digital_twin: Optional[DigitalTwinPreview] = None
    items: Optional[list[FoodItemEstimate]] = None
    atwater_warning: Optional[str] = None
    container_type: Optional[str] = None
    low_confidence_container: bool = False


class TraceSpan(BaseModel):
    stage: str
    trace_id: str
    status: str = "ok"
    started_at: datetime
    duration_ms: float = 0.0
    error: Optional[str] = None


class ScanJob(BaseModel):
    job_id: str
    trace_id: str = ""
    mode: ScanMode
    status: JobStatus
    stage: PipelineStage
    progress_pct: int = Field(ge=0, le=100)
    dry_run: bool = False
    created_at: datetime
    updated_at: datetime
    spans: list[TraceSpan] = Field(default_factory=list)
    partial_result: Optional[NutritionEstimate] = None
    result: Optional[NutritionEstimate] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    dry_run_mode: bool
    hardware_profile: str
    capabilities: dict[str, bool]


class MealLogCreate(BaseModel):
    food_label: str = Field(min_length=1, max_length=120)
    estimated_weight_g: float = Field(gt=0)
    volume_cm3: Optional[float] = Field(default=None, ge=0)
    calories_kcal: float = Field(ge=0)
    protein_g: float = Field(default=0.0, ge=0)
    carbs_g: float = Field(default=0.0, ge=0)
    fat_g: float = Field(default=0.0, ge=0)
    fiber_g: float = Field(default=0.0, ge=0)
    scan_mode: str = Field(default="fast")
    job_id: Optional[str] = None
    logged_date: Optional[str] = Field(default=None, description="YYYY-MM-DD client local date")
    local_date: Optional[str] = Field(default=None, description="Alias for client YYYY-MM-DD local date")


class MealLogEntry(BaseModel):
    id: int
    logged_date: str
    food_label: str
    estimated_weight_g: float
    volume_cm3: Optional[float] = None
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    scan_mode: str
    job_id: Optional[str] = None
    created_at: str


class CalorieGoalUpdate(BaseModel):
    daily_calorie_target: float = Field(gt=500, le=10000)
    protein_target_g: float = Field(default=140.0, ge=0, le=500)
    carbs_target_g: float = Field(default=180.0, ge=0, le=800)
    fat_target_g: float = Field(default=60.0, ge=0, le=300)


class CalorieGoal(BaseModel):
    daily_calorie_target: float
    protein_target_g: float
    carbs_target_g: float
    fat_target_g: float


class DailySummary(BaseModel):
    date: str
    daily_calorie_target: float
    protein_target_g: float
    carbs_target_g: float
    fat_target_g: float
    calories_consumed: float
    calories_remaining: float
    is_in_deficit: bool
    protein_consumed_g: float
    carbs_consumed_g: float
    fat_consumed_g: float
    fiber_consumed_g: float
    meal_count: int
    meals: list[MealLogEntry]


class FoodSearchResult(BaseModel):
    query: str
    label: str
    density_g_per_cm3: float
    default_serving_g: float
    per_100g: MacroBreakdown
    source: str


class NutritionLabelData(BaseModel):
    serving_size: Optional[str] = None
    serving_weight_g: float = 100.0
    servings_per_container: Optional[float] = None
    calories_per_serving: float = 0.0
    protein_g: float = 0.0
    carbs_g: float = 0.0
    fat_g: float = 0.0
    fiber_g: float = 0.0


class LabelScanResponse(BaseModel):
    parsed_label: NutritionLabelData
    servings_consumed: float = 1.0
    estimate: NutritionEstimate


class CalibrationFeedbackCreate(BaseModel):
    job_id: Optional[str] = None
    food_label: str = Field(min_length=1, max_length=120)
    scale_method: str = Field(default="unknown", max_length=64)
    estimated_weight_g: float = Field(gt=0)
    actual_weight_g: Optional[float] = Field(default=None, gt=0)
    estimated_length_cm: Optional[float] = Field(default=None, ge=0)
    actual_length_cm: Optional[float] = Field(default=None, gt=0)
    container_type: Optional[str] = Field(default=None, max_length=32)


class CalibrationFeedbackEntry(BaseModel):
    id: int
    job_id: Optional[str] = None
    food_label: str
    scale_method: str
    estimated_weight_g: float
    actual_weight_g: Optional[float] = None
    estimated_length_cm: Optional[float] = None
    actual_length_cm: Optional[float] = None
    weight_error_pct: Optional[float] = None
    length_error_pct: Optional[float] = None
    container_type: Optional[str] = None
    created_at: str


class CalibrationStats(BaseModel):
    sample_count: int
    weight_mape_pct: Optional[float] = None
    length_mape_pct: Optional[float] = None
    mean_weight_bias_pct: Optional[float] = None
    by_scale_method: dict[str, dict[str, float]] = Field(default_factory=dict)
