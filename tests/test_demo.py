"""Demo mode: recorded detections replayed through the live pipeline, always labelled."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import demo, main, navigation  # noqa: E402

RECORDING = Path(__file__).resolve().parent.parent / "demo" / "scenes.json"

FIXTURE = {
    "meta": {"object_schema": "coco", "object_model": "yolov8n.pt"},
    "keywords": ["exit", "washroom"],
    "scenes": [
        {"id": "a", "description": "chair and exit sign", "image": "a.jpg", "simulated": False, "frame": {"w": 400, "h": 600},
         "raw": {"objects": [], "hazards": [{"label": "chair", "raw": "chair", "box": [0.7, 0.4, 0.9, 0.9],
                                             "conf": 0.9, "kind": "hazard"}],
                 "texts": [{"label": "EXIT", "box": [0.1, 0.1, 0.3, 0.2], "conf": 0.9, "angle": 0.0, "kind": "text",
                            "quad": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.2], [0.1, 0.2]]}]}},
        {"id": "b", "description": "simulated stairs", "image": "b.jpg", "simulated": True, "frame": {"w": 400, "h": 600},
         "raw": {"objects": [], "texts": [],
                 "hazards": [{"label": "stairs going down", "raw": "stairs_down", "box": [0.3, 0.55, 0.7, 0.95],
                              "conf": 0.9, "kind": "hazard"}]}},
    ],
    "routes": [{"query": "mysore palace", "aliases": ["palace"], "origin": {"name": "Test Origin", "lat": 12.3, "lon": 76.6},
                "response": {"provider": "nominatim+osrm", "destination": "mysore palace", "resolved": True,
                             "display_name": "Mysore Palace, Mysuru", "dest_lat": 12.305, "dest_lon": 76.655,
                             "distance_m": 9000.0, "duration_s": 1200.0, "error": None, "maps_url": "https://maps",
                             "speech": "Mysore Palace is approximately 9.0 kilometres away. Estimated travel time by road is 20 minutes."}}],
}


def jpeg(w=400, h=600):
    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


@pytest.fixture
def demo_on(monkeypatch, tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(jpeg())
    (tmp_path / "scenes.json").write_text(json.dumps(FIXTURE), encoding="utf-8")
    monkeypatch.setattr(demo, "ENABLED", True)
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "_cache", None)
    monkeypatch.setattr(main, "object_provider", demo.DemoObjectDetector())
    monkeypatch.setattr(main, "text_provider", demo.DemoTextDetector())
    monkeypatch.setitem(main._state, "ready", True)
    monkeypatch.setitem(main._state, "error", None)
    main._rate.clear()
    return TestClient(main.app)


def post(client, lane, **data):
    main._rate.clear()
    return client.post(f"/api/detect/{lane}", files={"frame": ("f.jpg", jpeg())}, data=data)


def test_recorded_detections_run_through_the_live_pipeline(demo_on):
    r = post(demo_on, "objects", scene=0).json()
    assert r["demo"] is True and r["scene"]["id"] == "a" and r["scene"]["simulated"] is False
    chair = r["hazards"][0]
    assert chair["label"] == "chair" and chair["box"] == [280, 240, 360, 540]      # scaled to the 400x600 frame
    assert chair["direction"] == "on your right" and chair["steps"] is not None     # live spatial analysis
    assert r["frame_quality"] == "normal"                                            # a blank upload is not "blurred" in demo
    t = post(demo_on, "text", scene=0, keyword="where is the exit").json()
    assert t["texts"][0]["label"] == "EXIT" and t["match"]["label"] == "EXIT"        # live whole-word search
    assert post(demo_on, "text", scene=0, keyword="men").json()["match"] is None


def test_simulated_stairs_scene_is_critical_and_flagged(demo_on):
    r = post(demo_on, "objects", scene=1).json()
    assert r["scene"]["simulated"] is True and "simulated" in r["scene"]["description"]
    assert r["hazards"][0]["critical"] is True and r["priority"] == 0
    assert r["speech"].startswith("Simulated. Warning!")       # any client that speaks this field says so too


def test_replay_ignores_the_client_frame_shape_tilt_and_calibration(demo_on):
    base = post(demo_on, "objects", scene=0).json()
    main._rate.clear()
    other = demo_on.post("/api/detect/objects", files={"frame": ("f.jpg", jpeg(720, 960))},
                         data={"scene": 0, "pitch": 30, "vfov": 50}).json()
    assert other["frame"] == base["frame"] == {"w": 400, "h": 600}     # the recorded frame, not the upload
    assert other["hazards"] == base["hazards"]                         # same steps, same caution level


def test_an_unpinned_request_reads_the_scene_clock_once(demo_on, monkeypatch):
    # The clock crosses a scene boundary in the middle of the request. The detections, the caption
    # and the simulated flag must still come from one scene.
    from types import SimpleNamespace
    ticks = iter([1007.9] + [1008.1] * 50)
    monkeypatch.setattr(demo, "_started", 1000.0)
    monkeypatch.setattr(demo, "SCENE_SECONDS", 8.0)
    monkeypatch.setattr(demo, "time", SimpleNamespace(time=lambda: next(ticks)))
    r = post(demo_on, "objects").json()
    assert r["scene"]["id"] == "a" and r["scene"]["simulated"] is False
    assert [h["label"] for h in r["hazards"]] == ["chair"]


def test_recorded_route_matches_whole_names_only(demo_on):
    assert demo.recorded_route("take me to mysore palace")["demo"] is True
    assert demo.recorded_route("palace")["demo"] is True               # a one-word alias matches only exactly
    for other in ("mysore", "palace road", "a", "summer palace hotel", "mysorepalace"):
        assert demo.recorded_route(other) is None, other


def test_scenes_follow_the_clock_unless_pinned(demo_on, monkeypatch):
    monkeypatch.setattr(demo, "_started", 1000.0)
    monkeypatch.setattr(demo, "SCENE_SECONDS", 8.0)
    demo.select(-1)
    assert demo.scene_index(now=1000.0) == 0 and demo.scene_index(now=1008.5) == 1 and demo.scene_index(now=1016.1) == 0
    demo.select(5)
    assert demo.scene_index(now=1000.0) == 1                                          # pinned, modulo the scene count
    demo.select(-1)


def test_health_and_scene_listing_say_demo(demo_on):
    h = demo_on.get("/api/health").json()
    assert h["demo"] is True and h["ready"] is True and h["object_schema"] == "coco"
    listing = demo_on.get("/api/demo/scenes").json()
    assert [s["id"] for s in listing["scenes"]] == ["a", "b"] and listing["scenes"][1]["simulated"] is True
    assert demo_on.get("/demo/images/a.jpg").status_code == 200
    for bad in ("../scenes.json", "scenes.json", "b.jpg", "..%2Fscenes.json"):
        assert demo_on.get(f"/demo/images/{bad}").status_code == 404


def test_demo_routes_are_off_when_demo_is_off(monkeypatch):
    monkeypatch.setattr(demo, "ENABLED", False)
    client = TestClient(main.app)
    assert client.get("/api/demo/scenes").status_code == 404
    assert client.get("/demo/images/a.jpg").status_code == 404
    monkeypatch.setitem(main._state, "ready", True)
    assert client.get("/api/health").json()["demo"] is False


def test_recorded_route_only_replaces_a_failed_live_lookup(demo_on, monkeypatch):
    def down(url, headers=None, timeout=None):
        raise OSError("offline")
    monkeypatch.setattr(navigation, "_get_json", down)
    monkeypatch.setattr(navigation.time, "sleep", lambda s: None)
    out = demo_on.post("/api/navigation", json={"destination": "Take me to Mysore Palace", "latitude": 12.3, "longitude": 76.6}).json()
    assert out["demo"] is True and out["resolved"] is True and out["distance_m"] == 9000.0
    assert out["speech"].startswith("Demo data, recorded from Test Origin.")
    assert "origin=12.3%2C76.6" in out["maps_url"] and "destination=12.305%2C76.655" in out["maps_url"]   # the user's origin, not the recorded one
    unknown = demo_on.post("/api/navigation", json={"destination": "Atlantis"}).json()
    assert unknown["demo"] is False and unknown["resolved"] is False and unknown["distance_m"] is None

    live = {"lat": "12.9", "lon": "77.5", "name": "Mysore Palace", "display_name": "Mysore Palace"}
    def up(url, headers=None, timeout=None):
        return [live] if url.startswith(navigation.NOMINATIM_URL) else {"code": "Ok", "routes": [{"distance": 500.0, "duration": 60.0}]}
    monkeypatch.setattr(navigation, "_get_json", up)
    fresh = demo_on.post("/api/navigation", json={"destination": "mysore palace", "latitude": 12.3, "longitude": 76.6}).json()
    assert fresh["demo"] is False and fresh["distance_m"] == 500.0                    # live data wins when reachable


def test_missing_recording_is_reported_not_faked(monkeypatch, tmp_path):
    monkeypatch.setattr(demo, "ENABLED", True)
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "_cache", None)
    # _warmup mutates the shared server state: register every key first so it is restored afterwards.
    for key in ("ready", "error", "warming", "components"):
        if key in main._state:
            monkeypatch.setitem(main._state, key, main._state[key])
        else:
            monkeypatch.setitem(main._state, key, None)
    main._warmup()
    assert main._state["ready"] is False and "Demo data unavailable" in main._state["error"]
    assert TestClient(main.app).get("/api/health").status_code == 503


@pytest.mark.skipif(not RECORDING.exists(), reason="demo/scenes.json not recorded yet")
def test_shipped_recording_is_complete_and_honestly_labelled():
    data = json.loads(RECORDING.read_text(encoding="utf-8"))
    assert data["meta"]["object_schema"] and data["meta"]["recorded_at"]
    ids = [s["id"] for s in data["scenes"]]
    assert len(ids) == len(set(ids)) >= 4
    for s in data["scenes"]:
        assert isinstance(s["simulated"], bool) and s["description"]
        assert (RECORDING.parent / "images" / s["image"]).exists()
        if s["simulated"]:
            assert "imulated" in s["description"]
        for lane in ("objects", "text"):
            api = s["api"][lane]
            assert {"objects", "hazards", "texts", "frame", "match", "speech"} <= set(api)
            assert api["frame"] == s["frame"]
        for group in ("objects", "hazards", "texts"):
            for item in s["raw"][group]:
                assert all(0.0 <= v <= 1.0 for v in item["box"]), (s["id"], item)
    # the only stairs-down detection in the recording is the simulated one
    for s in data["scenes"]:
        if any(i.get("raw") == "stairs_down" for i in s["raw"]["hazards"]):
            assert s["simulated"] is True
    for r in data["routes"]:
        assert r["response"]["resolved"] is True and r["response"]["distance_m"] > 0 and r["origin"]["name"]
