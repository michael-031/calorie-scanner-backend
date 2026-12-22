"""Regression tests for multi-food 3DGS volume allocation and macro grounding."""

from app.pipeline_c.orchestrator import _compute_multi_item_density, _ground_3d_multi_items
from app.services.gemini_vision import GeminiFoodItem, GeminiFoodPrediction


def _sample_plated_meal() -> GeminiFoodPrediction:
    return GeminiFoodPrediction(
        food_label="Pork Chop with Wild Rice, Brussels Sprouts, Strawberries, and Milk",
        estimated_weight_g=590.0,
        confidence=0.9,
        calories_kcal=620.0,
        protein_g=42.0,
        carbs_g=64.0,
        fat_g=21.0,
        fiber_g=8.5,
        reasoning="Standard 26 cm dinner plate with 5 cm ArUco marker beside it.",
        density_g_per_cm3=0.9,
        container_type="plate",
        items=[
            GeminiFoodItem(
                food_label="Grilled Pork Chop",
                estimated_weight_g=140.0,
                confidence=0.92,
                calories_kcal=280.0,
                protein_g=31.0,
                carbs_g=0.0,
                fat_g=16.0,
                fiber_g=0.0,
                density_g_per_cm3=1.05,
                state="cooked",
                container_type="plate",
            ),
            GeminiFoodItem(
                food_label="Cooked Wild Rice",
                estimated_weight_g=130.0,
                confidence=0.89,
                calories_kcal=131.0,
                protein_g=5.2,
                carbs_g=27.7,
                fat_g=0.4,
                fiber_g=2.3,
                density_g_per_cm3=0.85,
                state="cooked",
                container_type="plate",
            ),
            GeminiFoodItem(
                food_label="Brussels Sprouts",
                estimated_weight_g=90.0,
                confidence=0.91,
                calories_kcal=38.0,
                protein_g=3.0,
                carbs_g=7.9,
                fat_g=0.3,
                fiber_g=3.4,
                density_g_per_cm3=0.60,
                state="cooked",
                container_type="plate",
            ),
            GeminiFoodItem(
                food_label="Fresh Strawberries",
                estimated_weight_g=80.0,
                confidence=0.94,
                calories_kcal=26.0,
                protein_g=0.5,
                carbs_g=6.1,
                fat_g=0.2,
                fiber_g=1.6,
                density_g_per_cm3=0.88,
                state="raw",
                container_type="plate",
            ),
            GeminiFoodItem(
                food_label="Whole Milk",
                estimated_weight_g=150.0,
                confidence=0.88,
                calories_kcal=91.5,
                protein_g=4.8,
                carbs_g=7.2,
                fat_g=5.0,
                fiber_g=0.0,
                density_g_per_cm3=1.03,
                state="raw",
                container_type="cup",
            ),
        ],
    )


def test_multi_item_3dgs_does_not_collapse_to_single_food():
    pred = _sample_plated_meal()
    comp_density = _compute_multi_item_density(pred)
    # Composite density should be a blend of meats, rice, veggies, fruit, and milk (not pure milk 1.03)
    assert 0.75 < comp_density < 0.98

    items, total_weight_g, total_macros, source = _ground_3d_multi_items(
        pred, total_volume_cm3=666.5, active_engine="tsdf"
    )
    assert len(items) == 5
    labels = [it.food_label for it in items]
    assert "Grilled Pork Chop" in labels
    assert "Cooked Wild Rice" in labels
    assert "Brussels Sprouts" in labels
    assert "Fresh Strawberries" in labels
    assert "Whole Milk" in labels
    assert "Multi-Item Grounded" in source

    # Every item has calibrated 3D volume, weight, and macros
    assert all((it.volume_cm3 or 0) > 0 and it.estimated_weight_g > 0 for it in items)
    assert round(sum(it.estimated_weight_g for it in items), 1) == total_weight_g
    assert round(sum(it.macros.calories_kcal for it in items), 1) == total_macros.calories_kcal
    assert round(sum(it.macros.protein_g for it in items), 1) == total_macros.protein_g
    assert round(sum(it.macros.carbs_g for it in items), 1) == total_macros.carbs_g
    assert round(sum(it.macros.fat_g for it in items), 1) == total_macros.fat_g
    assert round(sum(it.macros.fiber_g for it in items), 1) == total_macros.fiber_g
    # Mixed meal has real fiber (unlike pure milk which had 0g fiber)
    assert total_macros.fiber_g > 4.0
