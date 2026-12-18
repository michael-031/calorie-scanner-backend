"""Tests for the SQLite Daily Calorie Deficit Log API and USDA search endpoint."""


def test_default_calorie_goal_and_update(client):
    resp = client.get("/api/v1/meals/goal")
    assert resp.status_code == 200
    assert resp.json()["daily_calorie_target"] == 1800.0

    upd = client.put(
        "/api/v1/meals/goal",
        json={
            "daily_calorie_target": 1650.0,
            "protein_target_g": 135.0,
            "carbs_target_g": 160.0,
            "fat_target_g": 55.0,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["daily_calorie_target"] == 1650.0
    assert upd.json()["protein_target_g"] == 135.0
    assert upd.json()["carbs_target_g"] == 160.0
    assert upd.json()["fat_target_g"] == 55.0


def test_logging_meals_computes_calorie_deficit_accurately(client):
    client.put("/api/v1/meals/goal", json={"daily_calorie_target": 1500.0, "protein_target_g": 120.0})

    m1 = client.post(
        "/api/v1/meals",
        json={
            "food_label": "Grilled Chicken Breast",
            "estimated_weight_g": 200,
            "calories_kcal": 330,
            "protein_g": 62,
            "carbs_g": 0,
            "fat_g": 7.2,
            "logged_date": "2026-12-17",
        },
    )
    assert m1.status_code == 201

    m2 = client.post(
        "/api/v1/meals",
        json={
            "food_label": "Cooked White Rice",
            "estimated_weight_g": 200,
            "volume_cm3": 235.3,
            "calories_kcal": 260,
            "protein_g": 5.4,
            "carbs_g": 56.4,
            "fat_g": 0.6,
            "scan_mode": "3dgs",
            "logged_date": "2026-12-17",
        },
    )
    assert m2.status_code == 201

    summary = client.get("/api/v1/meals/today", params={"date": "2026-12-17"}).json()
    assert summary["meal_count"] == 2
    assert summary["calories_consumed"] == 590.0
    assert summary["calories_remaining"] == 910.0
    assert summary["is_in_deficit"] is True
    assert summary["protein_consumed_g"] == 67.4


def test_exceeding_target_marks_not_in_deficit(client):
    client.put("/api/v1/meals/goal", json={"daily_calorie_target": 1200.0, "protein_target_g": 100.0})
    client.post(
        "/api/v1/meals",
        json={
            "food_label": "Large Meal",
            "estimated_weight_g": 600,
            "calories_kcal": 1350,
            "logged_date": "2026-12-17",
        },
    )

    summary = client.get("/api/v1/meals/today", params={"date": "2026-12-17"}).json()
    assert summary["is_in_deficit"] is False
    assert summary["calories_remaining"] == -150.0


def test_delete_meal_removes_entry_and_missing_returns_404(client):
    created = client.post(
        "/api/v1/meals",
        json={
            "food_label": "Apple",
            "estimated_weight_g": 182,
            "calories_kcal": 95,
            "logged_date": "2026-12-17",
        },
    ).json()

    del_resp = client.delete(f"/api/v1/meals/{created['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    missing_resp = client.delete(f"/api/v1/meals/{created['id']}")
    assert missing_resp.status_code == 404


def test_food_search_endpoint_returns_per_100g_macros(client):
    resp = client.get("/api/v1/scan/search", params={"q": "banana"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "Banana"
    assert body["density_g_per_cm3"] == 0.94
    assert body["per_100g"]["calories_kcal"] == 89.0
