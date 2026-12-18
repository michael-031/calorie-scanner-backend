import pytest

from app.observability.metrics import metrics
from app.observability.tracing import trace_stage
from app.schemas import TraceSpan


def test_request_preserves_custom_trace_id_header(client):
    resp = client.get("/health", headers={"X-Trace-ID": "trace-custom-123"})
    assert resp.status_code == 200
    assert resp.headers["X-Trace-ID"] == "trace-custom-123"


def test_request_generates_trace_id_when_missing(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert len(resp.headers["X-Trace-ID"]) >= 8


def test_metrics_endpoint_tracks_http_calls_and_errors(client):
    client.get("/health")
    client.get("/api/v1/scan/nonexistent-job-id")

    snap = client.get("/metrics").json()
    assert snap["http_routes"]["GET /health"]["calls"] == 1
    assert snap["http_routes"]["GET /health"]["errors"] == 0
    assert snap["http_routes"]["GET /api/v1/scan/nonexistent-job-id"]["errors"] == 1


def test_trace_stage_records_span_and_failure_metrics():
    spans: list[TraceSpan] = []

    with trace_stage("extract_frames", job_id="job_1", trace_id="tid_1", spans_out=spans):
        pass

    with pytest.raises(RuntimeError, match="boom"):
        with trace_stage("colmap_poses", job_id="job_1", trace_id="tid_1", spans_out=spans):
            raise RuntimeError("boom")

    assert len(spans) == 2
    assert spans[0].stage == "extract_frames"
    assert spans[0].status == "ok"
    assert spans[1].stage == "colmap_poses"
    assert spans[1].status == "error"
    assert spans[1].error == "boom"

    stage_metrics = metrics.snapshot()["pipeline_stages"]
    assert stage_metrics["extract_frames"]["calls"] == 1
    assert stage_metrics["colmap_poses"]["errors"] == 1
    assert stage_metrics["colmap_poses"]["last_error"] == "boom"
