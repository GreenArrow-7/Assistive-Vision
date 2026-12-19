"""Destination resolution and route metrics, then an explicit Maps handoff URL.

Geocoding: Nominatim (OpenStreetMap). Routing: the public OSRM demo server for
the vehicle figure and the FOSSGIS foot router for walking time and turn-by-turn
steps. With GOOGLE_MAPS_API_KEY set, Google Places (New) and Routes are asked
first and the keyless services remain the fallback. All are keyless or keyed server-side and are called from this server only, so the phone never
talks to a third party and their usage policies (identifying User-Agent,
about one request per second) are enforced in one place.

No distance or time is ever invented. If geocoding or routing fails, the
response says so (`resolved` false, `error` set) and the spoken text explains
the gap. The client must speak `speech` as returned and must never fill in
numbers of its own.

ponytail: OSRM driving profile only. Swap RouteProvider for Google Directions
when a billing-enabled key exists; the response schema does not change.
"""
import json
import math
import os
import re
import threading
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from http.client import HTTPException

from pydantic import BaseModel, Field, model_validator

NOMINATIM_URL = os.getenv("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")
OSRM_URL = os.getenv("OSRM_URL", "https://router.project-osrm.org/route/v1/driving")
USER_AGENT = os.getenv("NAV_USER_AGENT", "AssistiveVision/1.9 (research prototype)")
# Real pedestrian routing: walking time and steps come from a router, not from a pace guess.
FOOT_URL = os.getenv("OSRM_FOOT_URL", "https://routing.openstreetmap.de/routed-foot/route/v1/foot")
GOOGLE_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")       # server-side only; never sent to the browser
GOOGLE_PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
GOOGLE_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
TIMEOUT_S = 8.0

_nominatim_lock = threading.Lock()
_nominatim_last = 0.0


def _get_json(url, headers=None, timeout=TIMEOUT_S):
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                **(headers or {})})
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _post_json(url, body, headers, timeout=TIMEOUT_S):
    req = Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                  headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **headers})
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class NavigationRequest(BaseModel):
    destination: str = Field(min_length=1, max_length=200)
    latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    # A destination already resolved by an earlier answer: re-routing after a wrong turn
    # must lead to the same place, not to whatever the name geocodes to this time.
    dest_latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    dest_longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_location(self):
        self.destination = self.destination.strip()
        if not self.destination:
            raise ValueError("Destination must not be blank")
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Latitude and longitude must be supplied together")
        if (self.dest_latitude is None) != (self.dest_longitude is None):
            raise ValueError("Destination latitude and longitude must be supplied together")
        return self


_NEAREST = re.compile(r"^(?:the\s+)?(nearest|closest|nearby)\s+(.+)$", re.IGNORECASE)


def _metres(a, b):
    """Great-circle distance between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * math.asin(math.sqrt(h))


def _search(params):
    global _nominatim_last
    with _nominatim_lock:
        # ponytail: Nominatim asks for at most one request per second; one
        # process-wide gate is enough at prototype scale.
        wait = 1.0 - (time.time() - _nominatim_last)
        if wait > 0:
            time.sleep(wait)
        _nominatim_last = time.time()
    return _get_json(NOMINATIM_URL + "?" + urlencode(params))


NEAREST_LIMIT = 40


def _place(hit, query):
    tags = hit.get("extratags") or {}
    return {"lat": float(hit["lat"]), "lon": float(hit["lon"]),
            # An unnamed map entry is called by its street, not by its whole postal address.
            "name": hit.get("name") or (hit.get("display_name") or query).split(",")[0].strip(),
            "unnamed": not hit.get("name"),
            "display_name": hit.get("display_name", ""),
            # Only what the map data itself states; absent stays absent.
            "opening_hours": tags.get("opening_hours"), "wheelchair": tags.get("wheelchair"), "open_now": None}


def geocode(query, near=None, nearest=False):
    """A Nominatim hit as {lat, lon, name, display_name}, or None.

    Normally the top hit, preferring results around `near`. With `nearest`
    (a request such as "the nearest hospital") the search is bounded to the
    area around the user and the closest candidate is chosen. The box grows
    from about 2 km to about 100 km and stops at the first one with a hit, so
    Nominatim's result cap rarely hides a closer place. `exhaustive` is False
    when the cap was reached: then the hit is "a nearby" place, not provably
    the nearest.
    ponytail: closest by straight line among Nominatim's candidates, not by
    road; an OSRM table over the candidates is the upgrade.
    """
    if nearest and near:
        lat, lon = near
        for span in (0.02, 0.05, 0.25, 1.0):
            data = _search({"q": query, "format": "jsonv2", "limit": NEAREST_LIMIT, "bounded": 1, "extratags": 1,
                            "viewbox": f"{lon - span},{lat + span},{lon + span},{lat - span}"})
            if data:
                best = min(data, key=lambda d: _metres(near, (float(d["lat"]), float(d["lon"]))))
                return {**_place(best, query), "exhaustive": len(data) < NEAREST_LIMIT}
        return None
    params = {"q": query, "format": "jsonv2", "limit": 1, "extratags": 1}
    if near:
        lat, lon = near
        # Roughly a 200 km box around the user, as a preference (not a bound).
        params["viewbox"] = f"{lon - 1},{lat + 1},{lon + 1},{lat - 1}"
    data = _search(params)
    return _place(data[0], query) if data else None


def route(origin, dest):
    """OSRM road route as {distance_m, duration_s}, or None."""
    (olat, olon), (dlat, dlon) = origin, dest
    data = _get_json(f"{OSRM_URL}/{olon},{olat};{dlon},{dlat}?overview=false")
    if data.get("code") != "Ok" or not data.get("routes"):
        return None
    top = data["routes"][0]
    return {"distance_m": float(top["distance"]), "duration_s": float(top["duration"])}


def spoken_distance(metres):
    if metres < 25:
        return "less than 50 metres"
    if metres < 950:
        return f"about {int(round(metres / 50.0) * 50)} metres"
    km = metres / 1000.0
    return f"approximately {km:.1f} kilometres" if km < 10 else f"approximately {int(round(km))} kilometres"


def spoken_duration(seconds):
    minutes = max(1, int(round(seconds / 60.0)))
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours, rest = divmod(minutes, 60)
    text = f"{hours} hour{'s' if hours != 1 else ''}"
    return text + (f" {rest} minute{'s' if rest != 1 else ''}" if rest else "")


# ponytail: the router here is the driving profile. The distance and the
# vehicle time are OSRM's. The walking time is NOT a service result: it is this
# app's own estimate, the routed road distance at a normal pace (4.5 km/h), and
# the sentence says so. A foot-profile router (self-hosted OSRM foot, or Google
# Directions walking) is the upgrade.
WALK_MPS = 1.25
WALK_LIMIT_S = 3 * 3600      # beyond about three hours on foot, walking is not offered as an option


def walkable(distance_m):
    return distance_m / WALK_MPS <= WALK_LIMIT_S


def spoken_summary(name, distance_m, duration_s):
    text = f"{name} is {spoken_distance(distance_m)} away. About {spoken_duration(duration_s)} by vehicle."
    if walkable(distance_m):
        text += f" Walking at a normal pace would take roughly {spoken_duration(distance_m / WALK_MPS)}."
    return text


def maps_url(destination, latitude=None, longitude=None, walking=True):
    # Walking directions unless the route is known to be too long to walk; then Maps picks its default.
    params = dict(api=1, destination=destination, dir_action="navigate")
    if walking:
        params["travelmode"] = "walking"
    if latitude is not None and longitude is not None:
        params["origin"] = f"{latitude},{longitude}"
    return "https://www.google.com/maps/dir/?" + urlencode(params)


_COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def _instruction(maneuver, name):
    """One OSRM maneuver as a sentence. Describes the route; it never says a road is safe to cross."""
    kind, mod = maneuver.get("type", ""), maneuver.get("modifier", "")
    road = f" onto {name}" if name else ""
    if kind == "depart":
        heading = _COMPASS[int((maneuver.get("bearing_after", 0) % 360) / 45 + 0.5) % 8]
        return f"Head {heading}" + (f" on {name}" if name else "")
    if kind == "arrive":
        side = f", on your {mod}" if mod in ("left", "right") else ""
        return "You are near the destination" + side
    if kind in ("roundabout", "rotary"):
        return f"At the roundabout, take exit {maneuver.get('exit', 1)}{road}"
    if mod == "uturn":
        return "Turn around"
    if mod == "straight" or kind in ("new name", "continue") and not mod:
        return f"Continue straight{road}"
    if mod.startswith("slight"):
        return f"Keep slightly {mod.split()[-1]}{road}"
    if mod.startswith("sharp"):
        return f"Turn sharply {mod.split()[-1]}{road}"
    return f"Turn {mod}{road}" if mod in ("left", "right") else f"Continue{road}"


def foot_route(origin, dest):
    """Pedestrian route as {distance_m, duration_s, steps, path}, or None.

    `steps` are the turns in order, each at its own coordinate; `path` is the
    route line as [lat, lon] points, which is what tells a wrong turn from GPS drift.
    """
    (olat, olon), (dlat, dlon) = origin, dest
    data = _get_json(f"{FOOT_URL}/{olon},{olat};{dlon},{dlat}?overview=full&geometries=geojson&steps=true")
    if data.get("code") != "Ok" or not data.get("routes"):
        return None
    top = data["routes"][0]
    steps = []
    for leg in top.get("legs") or []:
        for st in leg.get("steps") or []:
            m = st.get("maneuver") or {}
            lon, lat = m.get("location", [None, None])
            if lat is None:
                continue
            steps.append({"instruction": _instruction(m, st.get("name", "")), "type": m.get("type", ""),
                          "modifier": m.get("modifier", ""), "distance_m": float(st.get("distance", 0.0)),
                          "lat": float(lat), "lon": float(lon)})
    line = ((top.get("geometry") or {}).get("coordinates")) or []
    stride = max(1, len(line) // 400)                  # bound the payload on long routes
    path = [[float(lat), float(lon)] for lon, lat in line[::stride]]
    if line and path[-1] != [float(line[-1][1]), float(line[-1][0])]:
        path.append([float(line[-1][1]), float(line[-1][0])])
    return {"distance_m": float(top["distance"]), "duration_s": float(top["duration"]), "steps": steps, "path": path}


_DAYS = {"Mo": "Monday", "Tu": "Tuesday", "We": "Wednesday", "Th": "Thursday", "Fr": "Friday",
         "Sa": "Saturday", "Su": "Sunday"}
_SIMPLE_HOURS = re.compile(r"^(Mo|Tu|We|Th|Fr|Sa|Su)(?:-(Mo|Tu|We|Th|Fr|Sa|Su))? (\d\d:\d\d)-(\d\d:\d\d)$")


def spoken_extras(place):
    """Opening and access facts exactly as listed. An unreadable or missing value says nothing."""
    out = []
    hours = (place.get("opening_hours") or "").strip()
    if place.get("open_now") is True:
        out.append("It is listed as open now.")
    elif place.get("open_now") is False:
        out.append("It is listed as closed right now.")
    elif hours == "24/7":
        out.append("It is listed as open 24 hours.")
    elif _SIMPLE_HOURS.match(hours):
        a, b, start, end = _SIMPLE_HOURS.match(hours).groups()
        out.append(f"Listed hours: {_DAYS[a]}" + (f" to {_DAYS[b]}" if b else "") + f", {start} to {end}.")
    wheelchair = place.get("wheelchair")
    if wheelchair in ("yes", True):
        out.append("It is listed as wheelchair accessible.")
    elif wheelchair in ("no", False):
        out.append("It is listed as not wheelchair accessible.")
    return " ".join(out)


class MapsHandoffProvider:
    """Keyless fallback: Maps resolves the destination after an explicit handoff."""

    def route(self, destination, latitude=None, longitude=None):
        return {
            "provider": "google_maps_handoff", "destination": destination,
            "resolved": False, "display_name": None, "dest_lat": None, "dest_lon": None,
            "distance_m": None, "duration_s": None, "error": None,
            "walk_distance_m": None, "walk_duration_s": None, "steps": [], "path": [],
            "place_label": None, "opening_hours": None, "wheelchair": None, "open_now": None,
            "maps_url": maps_url(destination, latitude, longitude),
            "speech": "Opening Google Maps for directions, distance and travel time.",
        }


# HTTPException: a connection cut in the middle of a response body (IncompleteRead) is not an OSError.
_FAILURES = (URLError, OSError, HTTPException, ValueError, KeyError, TypeError, IndexError, AttributeError)


def _target(destination):
    """(query, label, nearest, note, concept): what to look up and what to call it.

    "the nearest hospital", "hospital" and "somewhere to see a doctor" are all
    requests for a KIND of place, resolved through the concept lexicon. A named
    place ("City Hospital") keeps its name: only a phrase that is wholly a
    concept is generalised, and a meaning-only match needs explicit place wording.
    """
    from . import semantics
    asked = _NEAREST.match(destination.strip())
    query = asked.group(2).strip() if asked else destination
    seen = semantics.interpret(destination)
    generic = bool(seen["place"] and seen["whole"] and
                   (seen["how"] in ("exact", "fuzzy") or seen["place_hint"]))
    if generic:
        return seen["place"]["query"], seen["label"], True, seen["place"].get("note"), seen
    return query, query, bool(asked), None, None


class RouteProvider:
    """Nominatim + OSRM. Every failure degrades to the Maps handoff, disclosed."""

    name = "nominatim+osrm"

    def _find(self, query, near, nearest, concept):
        return geocode(query, near, nearest=nearest)

    def _walk(self, origin, dest):
        return foot_route(origin, dest)

    def _drive(self, origin, dest):
        return route(origin, dest)

    def route(self, destination, latitude=None, longitude=None, dest_latitude=None, dest_longitude=None):
        out = MapsHandoffProvider().route(destination, latitude, longitude)
        out["provider"] = self.name
        near = (latitude, longitude) if latitude is not None and longitude is not None else None
        query, label, nearest, note, concept = _target(destination)
        if nearest and near is None:
            out.update(error="location_unavailable",
                       speech=f"I need your current location to find the nearest {label}.")
            return out
        if dest_latitude is not None:
            place = {"lat": dest_latitude, "lon": dest_longitude, "name": destination, "display_name": destination}
            nearest = False
        else:
            try:
                place = self._find(query, near, nearest, concept)
            except _FAILURES:
                out.update(error="geocoder_unavailable",
                           speech="I couldn't look up that destination right now.")
                return out
        if not place:
            out.update(error="destination_not_found",
                       speech=(f"I couldn't find a {label} near you." if concept else
                               f"I couldn't find {destination}. Please try a different name."))
            return out
        name = place["name"]
        out.update(display_name=place["display_name"], dest_lat=place["lat"], dest_lon=place["lon"],
                   place_label=label if nearest else None, opening_hours=place.get("opening_hours"),
                   wheelchair=place.get("wheelchair"), open_now=place.get("open_now"),
                   maps_url=maps_url(f"{place['lat']},{place['lon']}", latitude, longitude))
        if near is None:
            out.update(error="location_unavailable",
                       speech=f"I found {name}, but I couldn't determine your current location, "
                              "so I can't estimate the distance.")
            return out
        target = (place["lat"], place["lon"])
        walk = drive = None
        try:
            walk = self._walk(near, target)
        except _FAILURES:
            pass
        try:
            drive = self._drive(near, target)
        except _FAILURES:
            pass
        if not walk and not drive:
            out.update(error="route_unavailable",
                       speech=f"I found {name}, but I couldn't calculate the route distance right now.")
            return out
        subject = name
        if nearest:
            at = "at " if place.get("unnamed") else ""
            subject = (f"The nearest {label} I found is {at}{name}. It" if place.get("exhaustive", True)
                       else f"A nearby {label} is {at}{name}. It")
        base = drive or walk
        on_foot = bool(walk) and walk["duration_s"] <= WALK_LIMIT_S
        if on_foot:
            # A routed pedestrian result: the time is the router's, not a pace estimate.
            speech = (f"{subject} is {spoken_distance(walk['distance_m'])} away on foot, "
                      f"about {spoken_duration(walk['duration_s'])} walking.")
            out.update(walk_distance_m=walk["distance_m"], walk_duration_s=walk["duration_s"],
                       steps=walk["steps"], path=walk["path"])
        elif drive:
            speech = spoken_summary(subject, drive["distance_m"], drive["duration_s"])
        else:
            speech = f"{subject} is {spoken_distance(walk['distance_m'])} away, which is too far to walk."
        extras = " ".join(x for x in (spoken_extras(place), note) if x)
        out.update(resolved=True, distance_m=base["distance_m"], duration_s=drive["duration_s"] if drive else None,
                   maps_url=maps_url(f"{place['lat']},{place['lon']}", latitude, longitude,
                                     walking=on_foot or walkable(base["distance_m"])),
                   speech=speech + (" " + extras if extras else ""))
        return out


def _decode_polyline(text):
    """Google encoded polyline -> [[lat, lon], ...]."""
    points, index, lat, lon = [], 0, 0, 0
    while index < len(text):
        for is_lon in (False, True):
            shift = result = 0
            while True:
                b = ord(text[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if is_lon:
                lon += delta
            else:
                lat += delta
        points.append([lat / 1e5, lon / 1e5])
    return points


class GoogleProvider(RouteProvider):
    """Google Places (New) text search and Routes walking directions.

    Used only when GOOGLE_MAPS_API_KEY is set. Any failure of either call falls
    back to the keyless service for that step, so a quota error degrades the
    answer instead of losing it. Fields are requested by mask: nothing that was
    not returned is ever filled in.
    """

    name = "google_places+routes"

    def _find(self, query, near, nearest, concept):
        body = {"textQuery": query, "maxResultCount": 5}
        if near:
            body["locationBias"] = {"circle": {"center": {"latitude": near[0], "longitude": near[1]},
                                               "radius": 5000.0 if nearest else 50000.0}}
        if nearest:
            body["rankPreference"] = "DISTANCE"
            if concept and concept["place"].get("google"):
                body["includedType"] = concept["place"]["google"]
        try:
            data = _post_json(GOOGLE_PLACES_URL, body, {
                "X-Goog-Api-Key": GOOGLE_KEY,
                "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.location,"
                                    "places.currentOpeningHours.openNow,places.accessibilityOptions"})
            hits = data.get("places") or []
        except _FAILURES:
            return super()._find(query, near, nearest, concept)
        if not hits:
            return None
        hit = min(hits, key=lambda p: _metres(near, (p["location"]["latitude"], p["location"]["longitude"]))) \
            if nearest and near else hits[0]
        access = (hit.get("accessibilityOptions") or {}).get("wheelchairAccessibleEntrance")
        return {"lat": float(hit["location"]["latitude"]), "lon": float(hit["location"]["longitude"]),
                "name": (hit.get("displayName") or {}).get("text") or query,
                "display_name": hit.get("formattedAddress", ""), "opening_hours": None,
                "open_now": (hit.get("currentOpeningHours") or {}).get("openNow"),
                "wheelchair": access, "exhaustive": True}

    def _walk(self, origin, dest):
        point = lambda p: {"location": {"latLng": {"latitude": p[0], "longitude": p[1]}}}
        try:
            data = _post_json(GOOGLE_ROUTES_URL, {"origin": point(origin), "destination": point(dest),
                                                  "travelMode": "WALK", "languageCode": "en"}, {
                "X-Goog-Api-Key": GOOGLE_KEY,
                "X-Goog-FieldMask": "routes.distanceMeters,routes.duration,routes.polyline.encodedPolyline,"
                                    "routes.legs.steps.navigationInstruction,routes.legs.steps.distanceMeters,"
                                    "routes.legs.steps.startLocation"})
            top = data["routes"][0]
            steps = []
            for leg in top.get("legs") or []:
                for st in leg.get("steps") or []:
                    nav, at = st.get("navigationInstruction") or {}, st["startLocation"]["latLng"]
                    man = nav.get("maneuver", "")
                    steps.append({"instruction": nav.get("instructions") or "Continue", "type": man,
                                  "modifier": "left" if "LEFT" in man else "right" if "RIGHT" in man else "",
                                  "distance_m": float(st.get("distanceMeters", 0)),
                                  "lat": float(at["latitude"]), "lon": float(at["longitude"])})
            if steps:
                steps.append({"instruction": "You are near the destination", "type": "arrive", "modifier": "",
                              "distance_m": 0.0, "lat": dest[0], "lon": dest[1]})
            return {"distance_m": float(top["distanceMeters"]), "duration_s": float(str(top["duration"]).rstrip("s")),
                    "steps": steps, "path": _decode_polyline(top["polyline"]["encodedPolyline"])}
        except _FAILURES:
            return super()._walk(origin, dest)


def provider():
    return GoogleProvider() if GOOGLE_KEY else RouteProvider()
