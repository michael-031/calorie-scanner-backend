from app.services.density import calculate_macros_from_weight, get_food_reference


def test_known_food_returns_expected_density():
    ref = get_food_reference("apple")
    assert ref.label == "Apple"
    assert ref.density_g_per_cm3 == 0.78


def test_unknown_food_falls_back_to_mixed_meal():
    ref = get_food_reference("mystery-dish-xyz")
    assert ref.label == "Plated Mixed Meal"
    assert ref.density_g_per_cm3 > 0


def test_calculate_macros_scales_linearly_with_weight():
    macros, source = calculate_macros_from_weight("chicken breast", weight_g=200.0)
    assert source == "Local USDA Reference Table"
    assert macros.calories_kcal == 330.0
    assert macros.protein_g == 62.0
    assert macros.fat_g == 7.2


def test_calculate_macros_uses_usda_override_when_provided():
    override = {"calories": 100.0, "protein": 10.0, "carbs": 20.0, "fat": 2.0, "fiber": 5.0}
    macros, source = calculate_macros_from_weight("apple", weight_g=150.0, usda_override=override)
    assert source == "USDA FoodData Central"
    assert macros.calories_kcal == 150.0
    assert macros.protein_g == 15.0
    assert macros.carbs_g == 30.0
