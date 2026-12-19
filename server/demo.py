"""Demo mode: recorded detector output replayed through the live pipeline.

`DEMO_MODE=true` swaps the two model adapters for players that return the
detections recorded earlier from real sample images by
`scripts/record_demo.py`. Everything after detection is the normal live code:
spatial analysis, hazard priority, temporal confirmation, whole-word search and
the spoken text. No ML model is loaded, so the server starts instantly and
needs neither weights, torch warm-up nor a GPU.

Demo output is never presented as live. `/api/health` and every analysis
response carry `"demo": true`, each scene says whether it is `simulated`, and
clients must announce demo mode to the user.

Scenes advance with wall-clock time (`DEMO_SCENE_SECONDS`), or a client can
pin one with the `scene` form field so the picture it shows and the detections
it receives always belong together.
"""
import contextvars
import copy
import json
import os
import re
import time
from pathlib import Path

ENABLED = os.getenv("DEMO_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}
ROOT = Path(os.getenv("DEMO_DIR", str(Path(__file__).resolve().parent.parent / "demo")))
SCENE_SECONDS = float(os.getenv("DEMO_SCENE_SECONDS", "8"))

_started = time.time()
_cache = None
_pinned = contextvars.ContextVar("demo_scene", default=None)


def data() -> dict:
    """The recording, loaded once. Raises a clear error when it is missing."""
    global _cache
    if _cache is None:
        path = ROOT / "scenes.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Record it with: python scripts/record_demo.py")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not loaded.get("scenes"):
            raise ValueError(f"{path} contains no scenes.")
        _cache = loaded
    return _cache


def meta() -> dict:
    try:
        return data().get("meta", {})
    except Exception:
        return {}


def scenes() -> list:
    return data()["scenes"]


def select(index) -> None:
    """Pin the scene for this request (client-supplied), or None for the clock."""
    _pinned.set(index if isinstance(index, int) and index >= 0 else None)


def scene_index(now=None) -> int:
    count = len(scenes())
    pinned = _pinned.get()
    if pinned is not None:
        return pinned % count
    elapsed = (time.time() if now is None else now) - _started
    return int(max(0.0, elapsed) // SCENE_SECONDS) % count


def current_scene(now=None) -> dict:
    return scenes()[scene_index(now)]


def frame_size() -> tuple:
    """(width, height) of the frame the current scene was recorded from."""
    f = current_scene().get("frame") or {}
    return int(f.get("w") or 480), int(f.get("h") or 640)


def public_scene(index=None) -> dict:
    """What a client may show about a scene: no detections, just the caption."""
    i = scene_index() if index is None else index % len(scenes())
    s = scenes()[i]
    return {"index": i, "id": s["id"], "description": s["description"],
            "simulated": bool(s.get("simulated", False)),
            "image": "/demo/images/" + s["image"], "seconds": SCENE_SECONDS}


def public_scenes() -> list:
    return [public_scene(i) for i in range(len(scenes()))]


def image_path(name: str):
    """Path of a recorded scene image, or None. Only names listed in the
    recording are served, so the route cannot be used to read other files."""
    allowed = {s["image"] for s in scenes()}
    return (ROOT / "images" / name) if name in allowed else None


def _scale(items, w: int, h: int) -> list:
    """Recorded boxes are normalised 0..1; return them in this frame's pixels."""
    out = []
    for it in items:
        d = copy.deepcopy(it)
        x1, y1, x2, y2 = it["box"]
        d["box"] = (int(round(x1 * w)), int(round(y1 * h)), int(round(x2 * w)), int(round(y2 * h)))
        if it.get("quad"):
            d["quad"] = [[float(px) * w, float(py) * h] for px, py in it["quad"]]
        out.append(d)
    return out


class DemoObjectDetector:
    """Same contract as interfaces.LocalObjectDetector: (objects, hazards)."""

    def detect(self, frame):
        h, w = frame.shape[:2]
        raw = current_scene()["raw"]
        return _scale(raw["objects"], w, h), _scale(raw["hazards"], w, h)


class DemoTextDetector:
    """Same contract as interfaces.LocalTextDetector: list of text items."""

    def detect(self, frame):
        h, w = frame.shape[:2]
        return _scale(current_scene()["raw"]["texts"], w, h)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _names(name: str, wanted: str) -> bool:
    """Whole words only: "take me to mysore palace" names "mysore palace", while
    "chamundipuram" or "bannerghatta zoo" do not name "chamundi" or "zoo"."""
    if not name:
        return False
    tokens = name.split()
    return name == wanted or (len(tokens) >= 2 and set(tokens) <= set(wanted.split()))


def recorded_route(destination: str):
    """A route recorded from the real geocoder and router, for use when they
    cannot be reached during a demo. Returns None for an unknown destination."""
    wanted = _norm(destination)
    if not wanted:
        return None
    for r in data().get("routes", []):
        names = [_norm(r["query"])] + [_norm(a) for a in r.get("aliases", [])]
        if any(_names(n, wanted) for n in names):
            out = copy.deepcopy(r["response"])
            origin = r.get("origin", {}).get("name", "the recorded starting point")
            out["demo"] = True
            out["provider"] = "recorded:" + str(out.get("provider", ""))
            out["speech"] = f"Demo data, recorded from {origin}. " + out["speech"]
            return out
    return None
