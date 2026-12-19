# Nexora: Assistive Vision System for Visually Impaired Users Using Oriented Text Detection

## Project overview
Nexora is a voice-first visual assistant. A FastAPI server on this computer runs the
YOLO object detector and the oriented-text OCR pipeline. Two clients use it: the web
client in `web/`, served by the same server, and the Android app in `../Nexora`. Both
read signs, detect supported objects and hazards, and speak short, prioritised
information. Nexora assists; it does not replace a cane, a guide dog, judgment, or a
trained mobility professional.

## Quick start
Run from this folder on Windows. Both scripts create `.venv` and install what is
missing on the first run.

| Goal | Command |
|---|---|
| Live mode: real camera, real models | `run.cmd` |
| Demo mode: recorded scenes; needs no camera, models or internet | `run_demo.cmd` |

Then open **http://localhost:8000** and say **start scanning**. The Android app is
built and installed from `../Nexora` (see its README). The manual commands are under
"Installation and environment setup" and "Running backend and frontend".

## Features and available modes
- **Live monitoring:** say Start, Start scan or Start scanning to start camera and both
  inference lanes. Announce stable new detections or meaningful changes once.
- **Environment scan:** say Scan environment for one concise current-view summary,
  then automatically return to change-based monitoring.
- **Keyword Search:** continuous scanning, normalized whole-token phrases, restricted
  one-edit fuzzy matching on long words, exact digits, two-frame text confirmation.
- **Navigation:** the server finds the destination with OpenStreetMap Nominatim and the
  road route with OSRM, and the app speaks the real distance and travel time. If either
  service does not answer, the app says so and gives no number. Google Maps opens only
  after the user says yes or "open maps". The Android app also offers Uber, and speaks
  a fare only when Uber's API returns one.
- **Demo mode:** replays recorded detector output, so the whole flow can be shown
  without a camera, models or internet. See "Demo mode".
- Large Start/mode/Stop/Repeat buttons, keyboard focus, zoom, high contrast, text
  transcript, voice commands, and portrait camera capture.
- Priority speech queue with cooldown, bounded backlog and hazard interruption.
- Partial inference failures are disclosed while available components continue.
- No permanent camera-frame or microphone recording by the application.

## Universal semantic search

One interpretation layer (`server/semantics.py`, driven by the data file
`server/lexicon.json`) serves every search path: camera objects, sign text,
nearby places and voice commands.

| step | handles | example |
|---|---|---|
| exact | a listed name, plural, or the listed word with a space in it | `loo`, `cash machine`, `wash room` |
| fuzzy | a spelling or pronunciation slip | `farmacy`, `hospitel`, `recepshun` |
| semantic | wording that is in no list, by sentence-embedding similarity | `somewhere to grab a bite`, `get some cash out` |

A word the language model already knows whole (`battle`, `palace`) is never
"corrected" into a listed name, and a phrase with a number in it (`room 205`)
is always a literal.

**Related is not equal.** A match carries one of three grades and is announced
accordingly: *exact* ("I found…"), *alternative* ("I can't see a hospital, but
there is a clinic, which may be an alternative"), *related* ("I can't confirm a
taxi, but I can see a car").

**Camera or map.** "Find a pharmacy sign" searches the camera view; "find the
nearest pharmacy" searches places around you; a bare "find pharmacy" is searched
in view and the other way is offered. What no loaded model can recognise (a
zebra crossing, for example) is declined in words rather than searched for.

To add a concept or a synonym, edit `server/lexicon.json`; the import-time
check refuses a name that would mean two things. The embedding model is
optional: `scripts/download_models.py` fetches it, `/api/health` reports
`semantics.embeddings`, and without it the exact and fuzzy steps still work.

## Assistive features and technical view

| feature | by voice | by touch |
|---|---|---|
| Scene description | "describe my surroundings", "describe again" | Describe Scene |
| Find mode | "find a chair", "change target", "stop finding" | Find Object |
| Text reader | "read text", "scan again", "repeat last reading", "stop reading" | Read Text |
| Follow-up | "where is the chair", "where is it", "how far is that" | |
| Navigation | "navigate to the library", "next instruction", "stop navigation" | Navigate |
| Introduction | "introduction" | Settings, Hear the introduction |
| Technical view | "technical demo" | Settings, Technical demo view, or open `/?technical` |

Every answer is composed from detections already in memory: nothing here adds an
inference loop, stores a frame, or calls a language model. The technical view
shows the `pipeline` field that each detect response carries and says
"Not available" for anything that was not measured.

The technical view is different from `DEMO_MODE`, which replays recorded
detections without a camera.

The microphone is paused while Nexora speaks, so speech is interrupted with
Stop speech or the Escape key. Directions are relative to the camera image.

API documentation is off unless `API_DOCS=true`. Forwarded client addresses are
believed only from `TRUSTED_PROXIES` (see `.env.example`).

## Interface theme and the assistant's orb

Every colour, gradient and shadow is a token in `web/theme.css`; `web/index.html`
uses the token names only (a test fails if it spells out a colour). The earlier
black and yellow scheme is kept as **High contrast** in Settings, and is applied
automatically when the system asks for more contrast.

The orb shows the app's real state and starts nothing itself (`avatarState()` in
`web/app.js`): `idle`, `listening`, `thinking`, `observing`, `speaking`, `error`,
and `high` / `critical` while a hazard announcement is on screen. It is
decoration for sighted users and hidden from screen readers; the spoken words
and the transcript are unchanged.

The avatar is `web/nexora-avatar.webp`, an original generated portrait (640 px,
27 KB) shown on the welcome screen and, small, in the assistant card. The CSS orb
sits behind it and is what shows if the picture cannot load. An idle loop is
optional: put `web/nexora-avatar-idle.webm` (silent, same portrait) in `web/` and
it replaces the still on the welcome screen, except for reduced motion and data
saver; it pauses when the page is hidden. Until then the motion is CSS only.

### Voice

Nexora speaks with the browser's own speech, and prefers a female-sounding
voice. A browser lists voices by name and language and never says how one
sounds, so there are two mechanisms, in this order:

1. **The user's choice.** Settings > Nexora's voice lists every voice this
   device offers for the app's language, with a Hear this voice button. A choice
   is kept in `prefs.voicePick` and is never overridden. This is the only thing
   that works on a phone whose voices carry no gender in their names, which is
   most Android phones ("English India" and nothing else).
2. **The automatic rule.** `pickVoice()` in `web/speech.js` matches name
   fragments of voices known to be female (`FEMALE_VOICE_HINTS`: Aria, Jenny,
   Google UK English Female, Samantha, Victoria, Zira, ...), best first, among
   voices of the app's language. With no match it keeps the language rule, then
   the browser's default. What it picked is remembered in `prefs.voice` so the
   voice stays the same between visits.

Browsers fill the voice list after the page loads, so the very first sentence
can be spoken before any voice is known, in the device default. `speech.js`
listens for `voiceschanged` and refreshes from then on.

No speech audio is sent anywhere: synthesis happens on the device.

## Architecture and system flow
```text
Phone camera -> resized JPEG -> FastAPI -> object detector + oriented text/OCR
                                         -> spatial analysis -> temporal checks
                                         -> search/context/priority -> JSON
Phone <- polygons + warnings + speech text <- response
Phone speech queue -> browser TTS
Navigation: GPS -> /api/navigation (Nominatim + OSRM) -> spoken distance and time
            -> user confirms -> Google Maps (or Uber on Android)
```
`server/interfaces.py` defines the detector contracts and the local adapters; demo
mode puts replay adapters behind the same contracts. The existing `startCamera`/`capture` functions form the browser camera
boundary; a wearable client can post JPEG frames to the same API. Speech recognition
and synthesis use browser APIs, so the server does not need microphone access.

## Technology stack and repository layout
Python 3.11/3.12, FastAPI, Pydantic, OpenCV, Ultralytics YOLO, EasyOCR (CRAFT),
vanilla HTML/CSS/JavaScript, browser media/geolocation/speech APIs.

| Location | Responsibility |
|---|---|
| `server/main.py` | API, bounded uploads, model warmup, independent object/OCR locks |
| `server/config.py`, `.env.example` | Validated runtime options |
| `server/detector.py`, `server/text_pipeline.py` | Model adapters, oriented quads and rectified OCR |
| `server/spatial.py` | Directions and conservative approximate object steps |
| `server/symbols.py`, `server/environment.py`, `server/priority.py` | Matching, summary selection, hazard ordering |
| `server/navigation.py` | Geocoding, road route, spoken distance and time, Maps link |
| `server/uber.py` | Uber fare estimate, only with a server token; never an invented fare |
| `server/demo.py`, `demo/` | Demo mode: replay adapters and the recorded scenes and routes |
| `run.cmd`, `run_demo.cmd` | One-command start for live and demo mode |
| `web/index.html`, `web/app.js` | Existing accessible UI and one orchestration entry point |
| `web/workflow.js`, `web/speech.js`, `web/realtime.js` | Command parser, singleton speech lifecycle, tracking and latest-frame lanes |
| `scripts/` | Dataset converters, validation/splitting, training, evaluation, HTTPS launcher |
| `tests/` | Python regressions and JavaScript state/queue tests |
| `docs/IMPLEMENTATION_LOG.md` | Inspection, changes, verification and limitations |

## Installation and environment setup
Run from the project root. Existing workspace already contains `.venv` and cached
models; a fresh installation needs dependencies and model downloads.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```
On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead.
For runtime-only installations, use `requirements.txt`. Demo mode alone needs only
`requirements-demo.txt` (no torch, about a minute to install). Use Node 24 for
frontend tests; no frontend package installation or build is needed.

## Running backend and frontend
```powershell
.\.venv\Scripts\python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000 --env-file .env
```
Open **http://localhost:8000**. FastAPI serves the frontend at the same origin.
Use `--host 0.0.0.0` when the Android app or a phone on the same Wi-Fi must reach the
server; `run.cmd` does this. For demo mode set the variable first:

```powershell
$env:DEMO_MODE = 'true'
.\.venv\Scripts\python.exe -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```
Interactive API documentation is at **http://localhost:8000/docs**.
`python -m server.main` also runs the app but does not load `.env` automatically.

Environment options include model paths, CPU/GPU device, inference size, confidence,
NMS, frame interval (milliseconds), OCR interval (sampled frames), speech cooldown
(seconds), step length, camera height/FOV, language and TTS rate. Do not put secrets
in the frontend. `.env` and `certs/` are ignored by Git.

## Model setup
Default object model: `yolov8n.pt` (COCO), downloaded by Ultralytics if missing.
Optional evaluated AV-6 model: `models/av_obstacle.pt`. Schema is validated from the
model class names. Two candidate checkpoints exist in this workspace; they have not
been promoted by this implementation. The AV-6 vocabulary lacks vehicles and must
not be represented as an outdoor hazard detector.

Default text path: cached or first-run downloaded EasyOCR English CRAFT detector and
recognizer. Output retains all four quad corners and an angle. Optional custom
`models/text_obb.pt` must be an OBB model; its proposals are perspective-rectified
before OCR. Invalid optional OBB weights fall back to CRAFT and warmup health reports
the unavailable component. OCR confidence gates recognized text.

Model limits: no text OBB checkpoint is present, and custom training for the full text
and hazard vocabulary is not finished. Historical candidate runs are retained; no new
training or accuracy claims are made here. Pits and descending stairs are not
detected by the default model, so the descending-stairs warning cannot fire in live
mode yet. Review model/dataset licenses separately from
the repository's MIT license before distributing weights.

## Demo mode
Demo mode exists so the project can be shown when the camera, the models or the
internet are not available. It does not invent detections. `scripts/record_demo.py`
ran the real detector and OCR once on the images in `demo/images/` and stored their
output in `demo/scenes.json`. Demo mode replays that recording through the same
priority, search and speech code as live mode. The replay ignores the uploaded frame
and the phone's tilt and calibration, so every client hears exactly what was recorded.

- Start it with `run_demo.cmd`, or set `DEMO_MODE=true` before starting the server.
- The app says "Demo mode. I am replaying recorded scenes, not the live camera." and
  shows a DEMO MODE banner with the scene number. `/api/health` reports `"demo": true`.
- Seven scenes play in a loop, 8 seconds each (`DEMO_SCENE_SECONDS`): three frames from
  the project's own campus walkthrough and three generated test signs (a tilted EXIT
  board, GENTS WASHROOM with a MENU board, PHARMACY with ROOM 204).
- The seventh scene, stairs going down, is **simulated**, because the shipped model has
  no such class. It is labelled SIMULATED on screen and each announcement from it
  starts with "Simulated."
- Things to say: **what is around me**, **find the exit**, **find the washroom**,
  **find pharmacy**, **find room 204**, **navigate to Mysore Palace**. The Android app
  also understands **read the text**.
- Routes: a live route is used whenever the route services answer. Otherwise four
  routes recorded from ATME College of Engineering, Mysuru (Mysore Palace, Mysore Zoo,
  Chamundi Hills, Bangalore Palace) are spoken, each starting with "Demo data,
  recorded from".
- The Android app has its own offline demo that needs no server: say **demo mode on**,
  or use the button in Settings. Pointing the app at a demo-mode server works too; it
  then still needs the camera permission, because it uploads frames, and it shows the
  server's recorded picture and says that the server is in demo mode.

Record again after changing the models or the sample images. This needs the full
`requirements.txt` and internet for the routes:
```powershell
.\.venv\Scripts\python.exe scripts\record_demo.py --android ..\Nexora\app\src\main\assets\demo
```

## HTTPS smartphone testing
Use a trusted HTTPS origin for phone camera/microphone access. A phone's localhost
is the phone itself; use the computer's LAN address on the same trusted network.
No LAN address is hard-coded.

With [mkcert](https://github.com/FiloSottile/mkcert) installed, create a local
certificate containing your chosen LAN address:
```powershell
$lanAddress = Read-Host 'Computer LAN IP address'
New-Item -ItemType Directory -Force certs
mkcert -install
mkcert -cert-file certs/dev.pem -key-file certs/dev-key.pem localhost 127.0.0.1 $lanAddress
.\scripts\run_https.ps1 -Certificate certs/dev.pem -Key certs/dev-key.pem
```
Follow mkcert's mobile instructions to install/trust **rootCA.pem** on your own test
phone. Never share **rootCA-key.pem**. Open `https://<LAN-address>:8443` on the phone.
The certificate must cover that address. Allow the server port on your private LAN
if needed. Certificate installation and phone testing are manual setup steps;
they have not been performed on your phone in this session.

### Without administrator rights

`mkcert -install` writes to the Windows trust store and needs an administrator. The phone does
not need it: it trusts **rootCA.pem** directly. So the CA can be kept with the project, and the
only manual step stays the one on the phone.

```powershell
$lanAddress = Read-Host 'Computer LAN IP address'
New-Item -ItemType Directory -Force certs\ca
$env:CAROOT = "$PWD\certs\ca"        # keeps the CA with the project, not in %LOCALAPPDATA%
.\mkcert.exe -cert-file certs/dev.pem -key-file certs/dev-key.pem localhost 127.0.0.1 $lanAddress
$env:DEMO_MODE = 'true'              # live mode needs torch; demo mode does not
.\.venv\Scripts\python.exe -m uvicorn server.main:app --host 0.0.0.0 --port 8443 --ssl-certfile certs/dev.pem --ssl-keyfile certs/dev-key.pem
```

- `CAROOT` matters when the shell runs inside a packaged app: there `%LOCALAPPDATA%` is
  redirected into `Packages\...\LocalCache`, so a CA written to the default location is invisible
  to an ordinary terminal.
- `mkcert.exe` is kept next to `cloudflared.exe` and is git-ignored in the same way.
- uvicorn is started directly because `run_https.ps1` cannot run while PowerShell's execution
  policy is `Restricted`. The arguments are the script's own.
- `curl.exe --cacert certs/ca/rootCA.pem` fails on Windows with "schannel: the revocation status
  is unknown": Windows curl will not trust a private CA that way, even a valid one. Use
  `curl.exe -k` to see whether the server answers at all; the phone is the real test.
- Checked on 1 November 2026 at `192.168.0.104:8443`: the page answered 200 (15,205 bytes) and
  `/api/health` reported `ready:true, demo:true`. The phone side was not tested.

The launcher uses Uvicorn's documented [TLS and environment-file settings](https://www.uvicorn.org/settings/).
A trusted HTTPS tunnel is another option, but it exposes the server and sends frames
through the tunnel provider. This prototype has no user authentication: keep it on
a trusted local network unless you add authenticated access and edge rate limits.

## Voice commands and controls
On opening, the app attempts the welcome prompt and microphone activation. Say
**Start scanning**, **Start scan**, **Start** or **Begin scanning** to enter live
monitoring. A browser may require a first tap or microphone permission; Start and
Enable voice remain available. Browser security restrictions cannot be bypassed.

| Command | Action |
|---|---|
| Scan environment / describe environment / what is around me | One current-view summary, then monitoring |
| Find washroom / pharmacy / exit / emergency exit / room 101 / stairs / reception | Persistent visual search |
| Where is / look for / I'm looking for / where can I find ... | Same search, natural wording |
| Navigate to / go to / take me to a destination | GPS with a deadline, spoken distance and time, then "Would you like me to open Google Maps?" |
| Yes / open maps, or No / cancel | Open Google Maps for the route, or return without opening it |
| Distance and time / how far is it / travel time | While scanning: the closest item in view. Otherwise: the route to the remembered destination |
| Stop / pause / stop scanning / stop camera | Camera and inference off; the app keeps listening |
| Stop microphone / stop listening / close app | Camera and microphone off |
| Cancel / never mind / forget it | End the search and keep monitoring, or return to the menu when not scanning |
| Back / go back / main menu | Return to the assistance menu |
| Repeat / help / mute / unmute | Speech controls. Mute is confirmed aloud first, because it also silences hazard warnings |

One SpeechRecognition instance is reused. Recognition is stopped and its `onend`
event is awaited before TTS; results are rejected during speech and a configurable
post-speech cooldown. A late old utterance cannot restart listening. The speech
queue is bounded and obsolete normal messages are discarded. If the recognizer
fails to stop, it is disabled rather than starting another session.

Navigation speaks the server's route summary first, then asks before opening Google
Maps in the same tab. If GPS is denied or times out, the app says it cannot estimate
the distance and Maps receives the destination without a fabricated origin. An
unanswered question stops waiting after 30 seconds; the visible Maps link and
"open maps" remain available. The distance and the vehicle time come from OSRM,
which assumes free-flowing roads, so real journeys in traffic take longer. The
walking time is Nexora's own estimate, not a service result: the route distance at
4.5 km/h. It is worded as an estimate and is left out beyond about three hours on foot.

Stop and page backgrounding cancel both processing lanes, stop media tracks and
clear overlays. Voice can be re-enabled with the persistent Enable voice control.
Calibration accepts an optional measured vertical field of view; distances remain
approximate. Ordinary scanning never asks the user to steer or steady the camera.

## API documentation
All image routes accept multipart `frame`, optional `keyword` (max 200 characters),
`mode` (`single` or `live`), `session`, `pitch` and `vfov`. An optional `component` selects `all`, `objects` or `text`; the two detection
paths select their named component automatically. Live clients should use a
fresh session ID per camera session. Frames are limited to 8 MiB including multipart
body and 20 million decoded pixels; inference resizes to at most 960 pixels per side.
In demo mode an optional `scene` number pins the recorded scene the response is replayed from.

| Endpoint | Behavior |
|---|---|
| `GET /api/health` or `/health` | Model readiness, actual schema, degraded components |
| `GET /api/config` | Public client options only |
| `POST /api/analyze/frame` or `/analyze` | Integrated frame processing |
| `POST /api/search`, `/api/environment` | Same integrated pipeline; search supplies keyword |
| `POST /api/detect/text`, `/api/detect/objects` | Independent OCR and object inference; the browser runs one request per lane |
| `POST /api/navigation` | JSON destination, optional latitude/longitude -> `resolved`, `display_name`, `distance_m`, `duration_s`, `speech`, `maps_url`, or an `error` of `geocoder_unavailable`, `destination_not_found`, `location_unavailable`, `route_unavailable`. "nearest hospital" style requests search outward from the user and pick the closest match found; if the result list was cut off, the place is called "a nearby" one, not "the nearest" |
| `POST /api/uber/estimate` | Pickup and drop-off -> fare from Uber's API when `UBER_SERVER_TOKEN` is set; otherwise `available: false` with the reason |
| `GET /api/demo/scenes`, `GET /demo/images/{name}` | Demo mode only: the recorded scenes and their pictures |

Responses include `texts` (quads/confidence), objects, hazards, match, speech, priority,
component errors, dimensions and measured processing milliseconds. 400: invalid
image; 413: oversized; 422: invalid parameters; 429: rate limit; 503: loading/busy.
A component failure can return 200 with explicit `component_errors`; clients must
surface this and never interpret an empty list as a safe path.

Coordinates refer to the returned resized frame. Object and OCR lanes have separate
locks and independent browser request loops. Each loop captures the latest frame
only when ready; there is no frame backlog. A busy split endpoint returns 503
immediately. Stale responses are ignored; overlays clear on failed/expired frames.

Detection memory uses label plus normalized overlap/position with one-to-one matching.
Normal detections require persistence; high-confidence immediate hazards can bypass
it. Unchanged active tracks stay silent, missed tracks disappear from the UI, and
tracks are retired after configured misses or expiry. Reappearing retired tracks
can be announced again. This is heuristic tracking, not guaranteed identity.

Blur is quality metadata, not a stop condition. OCR uses conditional contrast
adjustment, oriented crops, bounded recognition retries and garbage filtering.
Darkness, severe blur, occlusion and missing model classes can still prevent detection.

Defaults: object request delay 350 ms, OCR delay 2000 ms, microphone cooldown 650 ms,
track lifetime 6500 ms, three missed observations, maximum accepted response age
4500 ms, GPS deadline 8000 ms, and two inference CPU threads. These are configurable
in `.env.example`. Delays are between completed requests; they are not an FPS claim.
The legacy combined API retains its frame-count OCR gate for compatibility.

## Dataset setup and training
Existing datasets, annotations, splits and candidate runs were preserved. Do not
mix COCO and AV class indices or evaluate against unreviewed pseudo-labels as truth.
Consult `docs/TRAINING.md`, `docs/DATA_SOURCING.md`, `scripts/train_obb.md`, and
`docs/ANNOTATION_BRIEF.md` for the existing workflows. Review historical counts and
claims against the actual files before using them in a paper.

Converters: `convert_icdar_to_obb.py`, `convert_cocotext_to_obb.py`,
`convert_synthtext_to_obb.py`. Split by source video using `prepare_split.py` to avoid
near-duplicate leakage. `train_local_baseline.py` and the Colab trainers enforce
class-coverage gates and write candidate checkpoints. Run each with `--help` before
choosing dataset/output paths. No dataset downloads are required or performed here.

## Testing
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
node --test --test-isolation=none tests/test_*.cjs
.\.venv\Scripts\python.exe scripts/smoke_test.py
```
The smoke test runs real models on generated horizontal/tilted signs and saves
actual outputs to `runs/prototype-smoke.json`. This is integration verification,
not a representative OCR accuracy benchmark. Python tests use test doubles where
needed and do not prove live-camera behavior. Windows sandbox users may need to run
pytest in a normal terminal so its temporary test directories are writable.

## Evaluation
`evaluate.py` retains separate raw-model and deployed-pipeline evaluation, latency
statistics and self-evaluation safeguards. Use its `--help` and existing dataset
configuration. YOLO validation supplies model mAP; do not substitute fixed-threshold
F1 for mAP.

`evaluate_text.py` evaluates supplied four-point polygons with rotated IoU, one-to-one
matching, precision, recall, F1, matched OCR exact accuracy, CER and WER:
```powershell
.\.venv\Scripts\python.exe scripts/evaluate_text.py annotations-and-predictions.json --output runs/text-evaluation.json
```
The file format is documented in that script. OCR metrics cover matched detections;
missed text reduces detection recall. Do not use generated test fixtures as paper
results. Real camera-to-speech, direction, step-distance and command-recognition
accuracy require labeled physical trials; no values are claimed for those here.

## Troubleshooting
- Camera denied/unavailable: use HTTPS, enable camera permission in browser settings,
  close other camera users, and choose the mode again. Navigation needs no camera.
- Microphone denied/unsupported: use buttons and typed queries; voice control is optional.
- Models loading/missing: inspect `/api/health`, server logs, paths and network access
  for first-run downloads. Once weights are cached, vision runs on the computer.
- Timeout/network failure: keep the server running and check the local address. Each inference lane has at
  most one outstanding request; object and OCR lanes can run concurrently.
- OCR errors: the system retries current frames automatically and adjusts low contrast. Missing
  detections are not evidence that the scene is clear.
- Distance or time not spoken for a destination: Nominatim or OSRM did not answer,
  or the place was not found. The spoken message says which. Set `NAV_USER_AGENT` in
  `.env` to a contact address, as Nominatim's usage policy asks.
- Geolocation denied: the app says it cannot estimate the distance; Maps can choose
  its own origin after handoff. No distance/time is fabricated. The [Maps URL integration](https://developers.google.com/maps/documentation/urls/get-started)
  uses encoded destination and optional origin; no frontend API key is required.

## Limitations and future work
Monocular object distances depend on assumed class height, camera height/FOV and
floor contact. They are approximate, conservatively rounded down, and unvalidated
for mobility safety. Sign/stair step estimates are withheld. Default pitch is zero;
portrait orientation can supply a tilt hint, but gyro availability is optional.
Calibration is approximate and must be checked against measurements.

CPU inference may take many seconds; no guaranteed real-time FPS is claimed. The
COCO fallback does not cover doors, walls, stairs or pits. Custom AV-6 coverage is
also incomplete. Future work: evaluated OBB/hazard models, metric depth calibration,
robust multi-frame tracking, authenticated deployment, offline speech recognition,
turn-by-turn walking guidance, user trials and a chest-camera client.

## September 12 real-time bug fixes
See [root causes, changed files and validation](docs/REALTIME_FIXES.md). No models,
datasets, or new runtime libraries were added. The previously tested v1.8 app is
extended in place; v1.9 changes the voice workflow to direct scanning. Navigation now
speaks the route and asks before opening Maps.
