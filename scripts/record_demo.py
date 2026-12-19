"""Record the demo scenes by running the REAL pipeline on sample images.

    python scripts/record_demo.py [--android ../Nexora/app/src/main/assets/demo] [--skip-routes]

For every scene this script
  1. loads the sample image (a frame from the project's own walkthrough
     footage, or a sign image generated here and labelled as generated),
  2. sends it through the actual FastAPI endpoints with the actual models
     (/api/detect/objects and /api/detect/text),
  3. stores the raw detector output (boxes normalised 0..1) for the server's
     demo mode, the full API responses for the offline Android demo, and the
     pipeline's own search result for each demo keyword.

One scene is SIMULATED and flagged as such: descending stairs. The trained
model has no stairs_down class yet (see /api/health `dormant_hazards`), so the
critical-hazard path is demonstrated with a hand-written detection that still
goes through the real spatial, priority and speech code. It is never recorded
as a detector result.

Routes are recorded from the live geocoder and router, then replayed only when
those services cannot be reached during a demo.
"""
import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("DEMO_MODE", None)          # recording must use the real models

from fastapi.testclient import TestClient  # noqa: E402

from server import main, navigation        # noqa: E402

OUT = ROOT / "demo"
FOOTAGE = ROOT / "datasets" / "av_raw" / "images"

# Words the offline demo can search for. Each is answered by the real matcher.
KEYWORDS = ["washroom", "restroom", "rest room", "toilet", "ladies", "exit", "emergency exit", "pharmacy",
            "room 204", "cabin", "atme", "chair", "person", "table", "door", "stairs", "plant", "potted plant",
            "menu", "men"]

# Destinations recorded for offline navigation demos.
DESTINATIONS = [("mysore palace", ["mysuru palace", "palace"]),
                ("bangalore palace", ["bengaluru palace"]),
                ("mysore zoo", ["mysuru zoo", "zoo"]),
                ("chamundi hills", ["chamundi hill", "chamundi"])]
ORIGIN_QUERY = "ATME College of Engineering, Mysuru"


def sign_image(lines, angle=0.0, panel_at=(0.5, 0.35), size=(720, 960)):
    """A plain generated sign board on a wall. `angle` tilts the board."""
    w, h = size
    img = np.full((h, w, 3), 205, np.uint8)
    img[int(h * 0.72):] = (170, 178, 186)                     # floor band
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.7, 4
    sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t in lines]
    pw = max(s[0] for s in sizes) + 70
    ph = sum(s[1] for s in sizes) + 40 * (len(lines) + 1)
    panel = np.full((ph, pw, 3), 255, np.uint8)
    cv2.rectangle(panel, (4, 4), (pw - 5, ph - 5), (20, 20, 20), 6)
    y = 40
    for text, (tw, th) in zip(lines, sizes):
        y += th
        cv2.putText(panel, text, ((pw - tw) // 2, y), font, scale, (10, 10, 10), thick, cv2.LINE_AA)
        y += 40
    if angle:
        m = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(ph * sin + pw * cos), int(ph * cos + pw * sin)
        m[0, 2] += nw / 2 - pw / 2
        m[1, 2] += nh / 2 - ph / 2
        panel = cv2.warpAffine(panel, m, (nw, nh), borderValue=(205, 205, 205))
        ph, pw = panel.shape[:2]
    cx, cy = int(w * panel_at[0]), int(h * panel_at[1])
    x0, y0 = max(0, min(w - pw, cx - pw // 2)), max(0, min(h - ph, cy - ph // 2))
    img[y0:y0 + ph, x0:x0 + pw] = panel
    return img


def two_signs(left, right):
    a = sign_image(left, panel_at=(0.5, 0.3), size=(360, 960))
    b = sign_image(right, panel_at=(0.5, 0.3), size=(360, 960))
    return np.hstack([a, b])


def placard(lines):
    img = np.full((960, 720, 3), 40, np.uint8)
    y = 380
    for text in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(img, text, ((720 - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 214, 10), 2, cv2.LINE_AA)
        y += th + 34
    return img


def footage(name):
    path = FOOTAGE / name
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Walkthrough frame missing: {path}")
    return img


# (id, description spoken/shown in demo mode, image factory, simulated detection or None)
# The walkthrough video is only 478x850. A corridor frame with a small "LADIES REST ROOM" sign was tried and
# left out: at that size the real OCR reads it as garbled text, and a demo should not replay a garbled reading.
SCENES = [
    ("cabin_signs", "Recorded frame from the project's own walkthrough: wall signs for the principal cabin and an accessible route.",
     lambda: footage("4c23ea05-c9c4-48f7-add7-a5db7f2e7b62_00052.jpg"), None),
    ("college_front", "Recorded frame from the project's own walkthrough: the college building with its tilted name board.",
     lambda: footage("4c23ea05-c9c4-48f7-add7-a5db7f2e7b62_00034.jpg"), None),
    ("campus_steps", "Recorded frame from the project's own walkthrough: campus steps with a plant beside them.",
     lambda: footage("4c23ea05-c9c4-48f7-add7-a5db7f2e7b62_00050.jpg"), None),
    ("exit_tilted", "Generated test sign: a tilted EXIT board, to show oriented text reading.",
     lambda: sign_image(["EXIT"], angle=-12, panel_at=(0.72, 0.3)), None),
    ("washroom_menu", "Generated test signs: GENTS WASHROOM on the left and a MENU board on the right.",
     lambda: two_signs(["GENTS", "WASHROOM"], ["MENU"]), None),
    ("pharmacy_room", "Generated test sign: PHARMACY and ROOM 204.",
     lambda: sign_image(["PHARMACY", "ROOM 204"], panel_at=(0.3, 0.3)), None),
    ("stairs_down_simulated", "Simulated hazard, not a detector result: stairs going down straight ahead.",
     lambda: placard(["SIMULATED HAZARD SCENE", "stairs going down ahead", "", "(the trained model has no",
                      "stairs-down class yet)"]),
     {"objects": [], "texts": [],
      "hazards": [{"label": "stairs going down", "raw": "stairs_down", "box": (0.28, 0.55, 0.72, 0.95),
                   "conf": 0.9, "kind": "hazard"}]}),
]


def jpeg(img):
    """Resize like the server does, so recorded pixel coordinates match the saved picture."""
    h, w = img.shape[:2]
    scale = main.MAX_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    assert ok
    return img, buf.tobytes()


def normalise(items, w, h):
    out = []
    for it in items:
        d = {k: (v.item() if isinstance(v, (np.floating, np.integer)) else v) for k, v in it.items()}
        x1, y1, x2, y2 = it["box"]
        d["box"] = [round(float(x1) / w, 5), round(float(y1) / h, 5), round(float(x2) / w, 5), round(float(y2) / h, 5)]
        if it.get("quad"):
            d["quad"] = [[round(float(px) / w, 5), round(float(py) / h, 5)] for px, py in it["quad"]]
        out.append(d)
    return out


def denormalise(items, w, h):
    out = []
    for it in items:
        d = copy.deepcopy(it)
        x1, y1, x2, y2 = it["box"]
        d["box"] = (int(round(x1 * w)), int(round(y1 * h)), int(round(x2 * w)), int(round(y2 * h)))
        if it.get("quad"):
            d["quad"] = [[px * w, py * h] for px, py in it["quad"]]
        out.append(d)
    return out


class Recorder:
    """Wraps the real providers, keeping a copy of what they returned before the pipeline annotates it."""

    def __init__(self):
        self.real_objects, self.real_text = main.object_provider, main.text_provider
        self.raw = None
        self.replay = None

    def install(self):
        rec = self

        class Obj:
            def detect(self, frame):
                h, w = frame.shape[:2]
                if rec.replay is not None:
                    return denormalise(rec.replay["objects"], w, h), denormalise(rec.replay["hazards"], w, h)
                objects, hazards = rec.real_objects.detect(frame)
                rec.raw["objects"], rec.raw["hazards"] = normalise(objects, w, h), normalise(hazards, w, h)
                return objects, hazards

        class Txt:
            def detect(self, frame):
                h, w = frame.shape[:2]
                if rec.replay is not None:
                    return denormalise(rec.replay["texts"], w, h)
                texts = rec.real_text.detect(frame)
                rec.raw["texts"] = normalise(texts, w, h)
                return texts

        main.object_provider, main.text_provider = Obj(), Txt()


def post(client, lane, data, keyword=""):
    main._rate.clear()
    r = client.post(f"/api/detect/{lane}", files={"frame": ("frame.jpg", data, "image/jpeg")},
                    data={"keyword": keyword, "mode": "single"})
    assert r.status_code == 200, (lane, r.status_code, r.text[:200])
    body = r.json()
    # A failed component would otherwise be recorded as "nothing in view" and replayed as a real result.
    assert not body["component_errors"], (lane, body["component_errors"])
    body.pop("timings_ms", None)
    body.pop("ms", None)
    body.pop("scene", None)
    return body


def record_routes():
    try:
        origin = navigation.geocode(ORIGIN_QUERY)
    except Exception as exc:                                   # network unavailable while recording
        print("  origin lookup failed:", exc)
        return []
    if not origin:
        print("  origin not found; no routes recorded")
        return []
    routes = []
    for query, aliases in DESTINATIONS:
        out = navigation.RouteProvider().route(query, origin["lat"], origin["lon"])
        if out["resolved"]:
            routes.append({"query": query, "aliases": aliases,
                           "origin": {"name": origin["name"], "lat": origin["lat"], "lon": origin["lon"]},
                           "response": out})
            print(f"  route {query}: {out['speech']}")
        else:
            print(f"  route {query}: NOT recorded ({out['error']})")
    return routes


def run(android_dir=None, skip_routes=False):
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    print("loading the real models ...")
    main._warmup()
    assert main._state["ready"], main._state
    assert not main._state["components"], f"a model failed to load, not recording: {main._state['components']}"
    rec = Recorder()
    rec.install()
    client = TestClient(main.app)
    scenes = []
    for sid, description, make, simulated in SCENES:
        img, data = jpeg(make())
        h, w = img.shape[:2]
        (OUT / "images" / f"{sid}.jpg").write_bytes(data)
        if simulated is None:
            rec.raw, rec.replay = {"objects": [], "hazards": [], "texts": []}, None
            api = {"objects": post(client, "objects", data), "text": post(client, "text", data)}
            raw = rec.raw
        else:
            raw = {k: [dict(i, box=list(i["box"])) for i in v] for k, v in simulated.items()}
            rec.replay = raw
            api = {"objects": post(client, "objects", data), "text": post(client, "text", data)}
        rec.replay = raw                                        # keyword runs replay; no second inference
        matches = {}
        for kw in KEYWORDS:
            found = {lane: post(client, lane, data, kw)["match"] for lane in ("objects", "text")}
            if found["objects"] or found["text"]:
                matches[kw] = found
        rec.replay = None
        scenes.append({"id": sid, "description": description, "image": f"{sid}.jpg",
                       "simulated": simulated is not None, "frame": {"w": w, "h": h},
                       "raw": raw, "api": api, "matches": matches})
        seen = [i["label"] for i in api["objects"]["objects"] + api["objects"]["hazards"]] + \
               [t["label"] for t in api["text"]["texts"]]
        print(f"  {sid}: {seen}  searchable: {sorted(matches)}")
    routes = [] if skip_routes else record_routes()
    meta = {"recorded_at": time.strftime("%Y-%m-%d"), "server_version": main.VERSION,
            "object_model": Path(main.config.OBJECT_MODEL_CUSTOM if main.detector.active_schema() == main.detector.SCHEMA_AV
                                 else main.config.OBJECT_MODEL).name,
            "object_schema": main.detector.active_schema(),
            "text_pipeline": "EasyOCR (CRAFT detector) with oriented quads",
            "note": "Detections were recorded from the real pipeline on the listed images. "
                    "Scenes marked simulated are hand-written and are not detector results."}
    payload = {"meta": meta, "keywords": KEYWORDS, "scenes": scenes, "routes": routes}
    (OUT / "scenes.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT / 'scenes.json'} with {len(scenes)} scenes and {len(routes)} routes")
    if android_dir:
        dest = Path(android_dir)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(OUT, dest)
        print(f"copied to {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--android", help="Android assets folder to receive a copy (app/src/main/assets/demo)")
    ap.add_argument("--skip-routes", action="store_true", help="do not call the geocoder and router")
    args = ap.parse_args()
    run(args.android, args.skip_routes)
