"""Pipeline metadata and the security corrections. No model is loaded."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server import main, perception, semantics, text_pipeline
from server.interfaces import LocalObjectDetector, LocalTextDetector

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setitem(main._state, "ready", True)
    main._rate.clear()
    yield
    main._rate.clear()


def post(path):
    frame = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))[1].tobytes()
    return TestClient(main.app).post(path, files={"frame": ("f.jpg", frame, "image/jpeg")})


class FakeProvider:
    def __init__(self, id, error=None):
        self.id, self.error, self.model = id, error, None if error else object()
        self.last_ms, self.last_count = 12.5, 2
        self.path, self.schema, self.every_n = f"models/{id}.pt", "coco", 1


# ---------- diagnostics carry what ran, and only that
def test_detector_timings_are_the_measured_ones(monkeypatch):
    def detect(_):
        main.object_provider.trace = [{"id": "general", "status": "active", "ms": 12.5, "count": 0}]
        return [], []
    monkeypatch.setattr(main.object_provider, "detect", detect)
    pipeline = post("/api/detect/objects").json()["pipeline"]
    assert pipeline["detectors"][0]["ms"] == 12.5
    assert pipeline["spatial_ms"] >= 0 and "text" not in pipeline


def test_a_lane_that_reported_nothing_gets_no_invented_stage(monkeypatch):
    monkeypatch.setattr(main.text_provider, "detect", lambda _: [])
    body = post("/api/detect/text").json()
    assert "text" not in body["pipeline"] and "detectors" not in body["pipeline"]


def test_diagnostics_of_a_previous_frame_are_not_reused(monkeypatch):
    main.text_provider.trace = {"engine": "stale"}
    monkeypatch.setattr(main.text_provider, "detect", lambda _: [])
    assert "stale" not in json.dumps(post("/api/detect/text").json())


def test_response_keeps_every_existing_field(monkeypatch):
    monkeypatch.setattr(main.object_provider, "detect", lambda _: ([], []))
    assert {"speech", "hazard_count", "blur", "frame_quality", "timings_ms", "object_active", "component_errors",
            "ocr_active", "priority", "keyword", "match", "match_type", "match_label", "hazards", "objects", "texts",
            "symbols", "frame", "ms", "demo", "scene"} <= set(post("/api/detect/objects").json())


class _Array:
    def __init__(self, value): self.value = np.array(value, dtype=np.float32)
    def cpu(self): return self
    def numpy(self): return self.value


def _fake_text_models(monkeypatch, recognised):
    class Obb:
        xyxyxyxy = _Array([[[20, 30], [120, 50], [112, 90], [12, 70]]])
        conf = _Array([.9])

    class Result:
        obb = Obb()

    class Model:
        def predict(self, *a, **k): return [Result()]

    class Reader:
        def recognize(self, *a, **k): return recognised

    monkeypatch.setattr(text_pipeline, "_get_obb", Model)
    monkeypatch.setattr(text_pipeline, "_get_reader", Reader)


def test_text_trace_reports_rotated_corners_without_changing_the_result(monkeypatch):
    _fake_text_models(monkeypatch, [(None, "EXIT", .95)])
    frame, trace = np.full((160, 160, 3), 128, np.uint8), {}
    traced = text_pipeline.detect_text(frame, trace)
    assert traced == text_pipeline.detect_text(frame)
    assert trace["engine"] == "yolov8n-obb" and trace["regions"][0]["read"] is True
    assert trace["regions"][0]["quad"] == traced[0]["quad"] and abs(traced[0]["angle"] - 11.3) < .2


def test_a_region_that_could_not_be_read_is_reported_not_invented(monkeypatch):
    _fake_text_models(monkeypatch, [(None, "EXIT", .1)])
    trace = {}
    assert text_pipeline.detect_text(np.full((160, 160, 3), 128, np.uint8), trace) == []
    assert trace["regions"][0]["read"] is False


def test_text_adapter_starts_each_frame_with_an_empty_trace(monkeypatch):
    monkeypatch.setattr(text_pipeline, "detect_text", lambda frame, trace: trace.update(engine="craft") or [])
    adapter = LocalTextDetector()
    adapter.trace = {"regions": [1]}
    adapter.detect(None)
    assert adapter.trace == {"engine": "craft"}


# ---------- a blind detector is not an empty room
def test_all_detectors_failed_is_an_error_not_an_empty_scene(monkeypatch):
    monkeypatch.setattr(perception, "providers", lambda: [FakeProvider("general", "boom"), FakeProvider("assistive", "boom")])
    monkeypatch.setattr("server.detector.detect_objects", lambda _: ([], []))
    with pytest.raises(RuntimeError):
        LocalObjectDetector().detect(None)


def test_one_surviving_detector_still_detects(monkeypatch):
    monkeypatch.setattr(perception, "providers", lambda: [FakeProvider("general"), FakeProvider("assistive", "boom")])
    monkeypatch.setattr("server.detector.detect_objects", lambda _: ([{"label": "chair"}], []))
    adapter = LocalObjectDetector()
    assert adapter.detect(None)[0]
    assert [p["status"] for p in adapter.trace] == ["active", "failed"]


def test_a_missing_weights_file_is_named_missing(monkeypatch):
    monkeypatch.setattr(perception, "providers", lambda: [FakeProvider("general")])
    assert perception.trace()[1] == {"id": "assistive", "status": "missing", "ms": None, "count": None}


def test_health_never_publishes_a_loader_message(monkeypatch):
    secret = r"C:\Users\someone\secret\weights.pt"
    monkeypatch.setattr(perception, "providers", lambda: [FakeProvider("general", secret)])
    monkeypatch.setattr(semantics, "status", lambda: {"embeddings": False, "embeddings_error": secret})
    text = TestClient(main.app).get("/api/health").text
    assert "someone" not in text and "weights.pt" not in text


def test_interpret_works_without_the_semantic_model(monkeypatch):
    monkeypatch.setattr(semantics._embedder, "session", None)
    semantics.targets.cache_clear()
    assert TestClient(main.app).post("/api/interpret", json={"text": "washroom"}).json()["concept"] == "washroom"


# ---------- who is calling
class FakeRequest:
    def __init__(self, peer, **headers):
        from starlette.datastructures import Headers
        self.client = type("C", (), {"host": peer})()
        self.headers = Headers({k.replace("_", "-"): v for k, v in headers.items()})


@pytest.mark.parametrize("peer,headers,expected", [
    ("203.0.113.7", {"x_forwarded_for": "1.1.1.1"}, "203.0.113.7"),
    ("203.0.113.7", {"cf_connecting_ip": "1.1.1.1"}, "203.0.113.7"),
    ("127.0.0.1", {"x_forwarded_for": "1.1.1.1, 198.51.100.9"}, "198.51.100.9"),
    ("127.0.0.1", {"x_forwarded_for": "1.1.1.1", "cf_connecting_ip": "198.51.100.9"}, "198.51.100.9"),
    ("127.0.0.1", {"x_forwarded_for": "not-an-ip"}, "127.0.0.1"),
    ("127.0.0.1", {}, "127.0.0.1"),
    ("::1", {"cf_connecting_ip": "2001:db8:1:2:aaaa::1"}, "2001:db8:1:2::/64"),
])
def test_client_key_cannot_be_chosen_by_the_caller(peer, headers, expected):
    assert main._client_key(FakeRequest(peer, **headers)) == expected


def test_rotating_a_forged_header_does_not_escape_the_limit(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT", 5)
    client = TestClient(main.app, client=("203.0.113.7", 4000))
    codes = [client.post("/api/interpret", json={"text": "exit"}, headers={"x-forwarded-for": f"10.1.1.{i}"}).status_code
             for i in range(7)]
    assert codes[-1] == 429


def test_the_address_table_stays_bounded_when_every_entry_is_recent(monkeypatch):
    monkeypatch.setattr(main, "MAX_TRACKED_IPS", 20)
    for i in range(80):
        main._rate_limited(f"client-{i}")
    assert len(main._rate) <= 20


def test_navigation_has_its_own_tighter_limit(monkeypatch):
    monkeypatch.setattr(main.config, "NAVIGATION_PER_MINUTE", 2)

    class NoRoute:
        def route(self, *a): return {"resolved": False, "error": "x", "speech": "x"}

    monkeypatch.setattr(main, "route_provider", NoRoute)
    client = TestClient(main.app)
    assert [client.post("/api/navigation", json={"destination": "library"}).status_code for _ in range(3)] == [200, 200, 429]
    assert client.post("/api/interpret", json={"text": "exit"}).status_code == 200


# ---------- public surface
@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_documentation_is_off_by_default(path):
    assert TestClient(main.app).get(path).status_code == 404


def test_page_headers_allow_the_devices_to_this_origin_only():
    headers = TestClient(main.app).get("/").headers
    assert "script-src 'self';" in headers["content-security-policy"]
    assert headers["permissions-policy"] == "camera=(self), microphone=(self), geolocation=(self)"
    assert headers["cache-control"] == "no-cache" and headers["x-content-type-options"] == "nosniff"


def test_results_are_never_cached():
    assert TestClient(main.app).get("/api/config").headers["cache-control"] == "no-store"


@pytest.mark.parametrize("name", ["assist", "overlay", "diagnostics"])
def test_new_scripts_are_served(name):
    assert TestClient(main.app).get(f"/{name}.js").status_code == 200


def test_other_files_are_not_served_as_scripts():
    assert TestClient(main.app).get("/config.js").status_code == 404


@pytest.mark.parametrize("pattern", ["certs/", "**/*.pem", "**/*.key", ".env", ".env.*", "mkcert.exe"])
def test_docker_context_excludes_secrets(pattern):
    assert pattern in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()


# ---- the redesigned page: a theme file and optional avatar art ----
def test_theme_is_served_and_revalidated():
    r = TestClient(main.app).get("/theme.css")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")
    assert r.headers["cache-control"] == "no-cache" and "--nx-violet" in r.text


def test_avatar_script_is_served():
    assert TestClient(main.app).get("/avatar.js").status_code == 200


@pytest.mark.parametrize("name", ["nexora-avatar.webp", "nexora-avatar-idle.webm"])
def test_avatar_art_is_optional(name):
    # Absent: 204, so the page keeps its orb and the console shows no failed request. Present: the file.
    r = TestClient(main.app).get("/" + name)
    present = (main.WEB.parent / name).is_file()
    assert r.status_code == (200 if present else 204)
    # "Not there" must never be cached: a CDN kept answering it for hours after the file was added.
    assert present or r.headers["cache-control"] == "no-store"


def test_an_asset_route_cannot_be_pointed_at_another_file():
    r = TestClient(main.app).get("/theme.css", params={"_name": "../server/main.py", "name": "../server/main.py"})
    assert r.headers["content-type"].startswith("text/css") and "--nx-bg" in r.text and "FastAPI" not in r.text
