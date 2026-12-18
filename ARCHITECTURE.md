# Backend High-Level Architecture & Observability (Pipeline C)

This document shows how every request and media upload travels through the backend, and how **Traces**, **Logs**, and **Metrics** pinpoint exactly which stage needs fixing when something fails or slows down.

---

## 1. End-to-End Request & Data Flow

```mermaid
flowchart TD
    Phone["Huawei Nova 9 (Expo React Native App)"]
    MW["FastAPI Observability Middleware\n(Assigns X-Trace-ID, logs request, records latency/status metrics)"]
    Routes["API Routes (/api/v1/scan/fast, /3dgs, /{job_id}, /metrics)"]
    Store["Disk Job Store (runs/<job_id>/job.json)\nStores status, spans/traces, result, error"]

    Phone -->|"HTTP + Photo/Video (Wi-Fi)"| MW
    MW --> Routes
    Routes --> Store

    subgraph FastMode["Fast Mode (Single Photo)"]
        F1["YOLOv8n Detector / Hint"]
        F2["Density & USDA Lookup"]
        F1 --> F2
    end

    subgraph ThreeDGS["High-Accuracy Mode (3DGS Orbit Video — Subprocess Isolated)"]
        S1["Stage 1: FFmpeg\n(30 frames @ 720p)"]
        S2["Stage 2: COLMAP Sparse\n(Poses + Reference Scale)"]
        S3["Stage 3: gsplat\n(7,000 iters, <=6 GB VRAM)"]
        S4["Stage 4: Open3D + Trimesh\n(RANSAC Plane Removal -> cm³)"]
        S5["Stage 5: Density x Volume -> USDA Calories"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    Routes -->|POST /fast| F1
    Routes -->|POST /3dgs (BackgroundTask)| S1
    F2 --> Store
    S5 --> Store

    MW -.->|"Structured Logs (trace_id, stage, ms)"| Console["VS Code Terminal / Log Stream"]
    MW -.->|"Counters & Stage Latencies"| Metrics["GET /metrics"]
```

---

## 2. The Three Pillars of Observability (Built-In, Zero Heavy Infra)

Because this backend runs locally on **8 GB RAM**, observability is built natively in lightweight Python without requiring Docker, Jaeger, or Prometheus locally:

| Pillar | Implementation | Where to Inspect |
| :--- | :--- | :--- |
| **Traces (Spans)** | Every request gets an `X-Trace-ID` header (or preserves an incoming one). Each Pipeline C stage records a `TraceSpan` (`stage`, `status`, `duration_ms`, `error`). | Response header `X-Trace-ID` + `job.spans` in `GET /api/v1/scan/{job_id}` |
| **Structured Logs** | Single-line JSON logs with `timestamp`, `level`, `trace_id`, `job_id`, `stage`, `duration_ms`, and `event`. | VS Code terminal running `uvicorn` |
| **Metrics** | In-memory counters & latency aggregates per HTTP route and per Pipeline C stage (`calls`, `errors`, `avg_ms`, `max_ms`). | `GET /metrics` |

---

## 3. How to Diagnose Failures Quickly

1. **Run the automated test suite in VS Code terminal:**
   ```powershell
   cd backend
   .\.venv\Scripts\Activate.ps1
   pytest -v
   ```
2. **Pinpoint a failing stage in a live scan:**
   - Grab the `trace_id` from the app/response header.
   - Check `GET /api/v1/scan/{job_id}` → inspect `spans[]` to see the exact stage with `"status": "error"` and its `duration_ms`.
   - Check `GET /metrics` → see which stage has rising `errors` or high `max_ms`.
