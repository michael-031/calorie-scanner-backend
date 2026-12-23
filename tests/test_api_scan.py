def test_health_endpoint_returns_hardware_profile(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dry_run_mode"] is True
    assert "720p" in body["hardware_profile"]


def test_supported_foods_catalog_is_non_empty(client):
    resp = client.get("/api/v1/scan/foods")
    assert resp.status_code == 200
    foods = resp.json()
    assert any(item["key"] == "apple" for item in foods)


def test_fast_scan_returns_calories_and_trace_span(client):
    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("apple.jpg", b"fake-jpeg-bytes", "image/jpeg")},
        data={"food_hint": "apple", "weight_override_g": "200"},
    )
    assert resp.status_code == 200
    job = resp.json()
    assert job["status"] == "completed"
    assert job["trace_id"] == resp.headers["X-Trace-ID"]
    assert job["result"]["food_label"] == "Apple"
    assert job["result"]["estimated_weight_g"] == 200.0
    assert job["result"]["macros"]["calories_kcal"] == 104.0
    assert len(job["spans"]) == 1
    assert job["spans"][0]["stage"] == "fast_mode_inference"


def test_3dgs_scan_executes_all_five_traced_stages(client):
    resp = client.post(
        "/api/v1/scan/3dgs",
        files={"video": ("orbit.mp4", b"fake-mp4-bytes", "video/mp4")},
        data={"food_label": "banana", "reference_cm": "5.0"},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # TestClient runs FastAPI BackgroundTasks synchronously before returning
    poll = client.get(f"/api/v1/scan/{job_id}")
    assert poll.status_code == 200
    job = poll.json()
    assert job["status"] == "completed"
    assert job["result"]["food_label"] == "Banana"
    assert job["result"]["volume_cm3"] > 0

    stages = [span["stage"] for span in job["spans"]]
    assert stages == [
        "extract_frames",
        "colmap_poses",
        "train_gsplat",
        "segment_and_volume",
        "nutrition_lookup",
    ]


def test_missing_job_returns_404(client):
    resp = client.get("/api/v1/scan/does-not-exist")
    assert resp.status_code == 404


def test_staged_upload_then_3dgs_scan_completes(client):
    up = client.post(
        "/api/v1/scan/upload",
        files={"file": ("orbit.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert up.status_code == 200
    body = up.json()
    assert body["size_bytes"] == len(b"fake-mp4-bytes")
    assert body["filename"] == "orbit.mp4"
    upload_id = body["upload_id"]

    resp = client.post(
        "/api/v1/scan/3dgs",
        data={"upload_id": upload_id, "food_label": "banana", "reference_cm": "5.0"},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    job = client.get(f"/api/v1/scan/{job_id}").json()
    assert job["status"] == "completed"
    assert [s["stage"] for s in job["spans"]] == [
        "extract_frames",
        "colmap_poses",
        "train_gsplat",
        "segment_and_volume",
        "nutrition_lookup",
    ]


def test_staged_upload_then_fast_scan_completes(client):
    up = client.post(
        "/api/v1/scan/upload",
        files={"file": ("apple.jpg", b"fake-jpeg-bytes", "image/jpeg")},
    )
    assert up.status_code == 200
    upload_id = up.json()["upload_id"]

    resp = client.post(
        "/api/v1/scan/fast",
        data={"upload_id": upload_id, "food_hint": "apple", "weight_override_g": "200"},
    )
    assert resp.status_code == 200
    job = resp.json()
    assert job["status"] == "completed"
    assert job["result"]["food_label"] == "Apple"
    assert job["result"]["estimated_weight_g"] == 200.0


def test_unknown_staged_upload_id_returns_404(client):
    resp = client.post(
        "/api/v1/scan/3dgs",
        data={"upload_id": "0123456789abcdef", "reference_cm": "5.0"},
    )
    assert resp.status_code == 404
